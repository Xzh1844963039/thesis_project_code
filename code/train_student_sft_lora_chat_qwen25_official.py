import argparse
import os
from typing import Any, Dict, Optional, List

import torch
import yaml
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    default_data_collator,
)
from transformers import __version__ as transformers_version

try:
    from peft import (
        LoraConfig,
        get_peft_model,
        prepare_model_for_kbit_training,
    )
except Exception:
    LoraConfig = None
    get_peft_model = None
    prepare_model_for_kbit_training = None


def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def maybe_smoke_path(path: str, smoke_test: bool) -> str:
    if not smoke_test:
        return path
    if path.endswith(".jsonl"):
        return path.replace(".jsonl", ".smoke.jsonl")
    return path + ".smoke"


def get_default_data_prefix(cfg: Dict[str, Any], model_key: str) -> str:
    paths_cfg = cfg.get("paths", {})
    if model_key == "qwen25_math_1p5b":
        return paths_cfg.get("sft_prefix_1p5b", "./out/sft_benchmark_chat_qwen25_math_1p5b")
    if model_key == "qwen25_math_7b":
        return paths_cfg.get("sft_prefix_7b", "./out/sft_benchmark_chat_qwen25_math_7b")
    raise ValueError(f"Unsupported model_key: {model_key}")


def build_paths(
    cfg: Dict[str, Any],
    model_key: str,
    mode: str,
    data_prefix: Optional[str] = None,
):
    assert mode in ("base", "final")

    model_path = cfg["models"][model_key]["model_name_or_path"]
    prefix = data_prefix or get_default_data_prefix(cfg, model_key)

    train_file = f"{prefix}.{mode}.train.jsonl"
    eval_file = f"{prefix}.{mode}.dev.jsonl"

    sft_cfg = cfg["sft"]
    smoke_test = bool(sft_cfg.get("smoke_test", False))

    train_file = maybe_smoke_path(train_file, smoke_test)
    eval_file = maybe_smoke_path(eval_file, smoke_test)

    output_dir = cfg["models"][model_key][f"{mode}_output_dir"]
    if smoke_test:
        output_dir = output_dir + "_smoke"

    return model_path, train_file, eval_file, output_dir


def build_tokenizer(model_path: str):
    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok


def build_supervised_example(example: Dict[str, Any], tokenizer, max_length: int):
    """
    只对 assistant 回复计算 loss。
    并且截断时优先保留 assistant 回复尾部（避免把最终答案截掉）。
    """
    messages: List[Dict[str, str]] = example["messages"]
    if not messages or len(messages) < 2:
        return {
            "input_ids": [],
            "attention_mask": [],
            "labels": [],
            "truncated": 0,
        }

    assistant_msg = messages[-1]
    if assistant_msg.get("role") != "assistant":
        raise ValueError("Last message must be assistant.")

    prompt_messages = messages[:-1]
    assistant_text = (assistant_msg.get("content") or "").strip()
    if tokenizer.eos_token and not assistant_text.endswith(tokenizer.eos_token):
        assistant_text = assistant_text + tokenizer.eos_token

    # prompt 只到 assistant 开始前
    prompt_text = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    prompt_ids = tokenizer(
        prompt_text,
        add_special_tokens=False,
        truncation=False,
    )["input_ids"]

    assistant_ids = tokenizer(
        assistant_text,
        add_special_tokens=False,
        truncation=False,
    )["input_ids"]

    truncated = 0

    # 如果 assistant 自己都太长，优先保留尾部（最终答案通常在尾部）
    if len(assistant_ids) >= max_length:
        assistant_ids = assistant_ids[-(max_length - 1):]
        truncated = 1

    remain_for_prompt = max_length - len(assistant_ids)
    if remain_for_prompt < 0:
        remain_for_prompt = 0

    # prompt 太长就从左边裁掉，优先保留靠近回答的上下文
    if len(prompt_ids) > remain_for_prompt:
        prompt_ids = prompt_ids[-remain_for_prompt:]
        truncated = 1

    input_ids = prompt_ids + assistant_ids
    attention_mask = [1] * len(input_ids)
    labels = [-100] * len(prompt_ids) + assistant_ids.copy()

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "truncated": truncated,
    }


def build_model(model_path: str, sft_cfg: Dict[str, Any]):
    load_in_4bit = bool(sft_cfg.get("load_in_4bit", False))
    fp16 = bool(sft_cfg.get("fp16", False))
    bf16 = bool(sft_cfg.get("bf16", False))
    use_lora = bool(sft_cfg.get("use_lora", True))

    quantization_config = None
    device_map = None

    if load_in_4bit:
        compute_dtype = torch.float16 if fp16 else (torch.bfloat16 if bf16 else torch.float32)
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        device_map = {"": 0} if torch.cuda.is_available() else None

    torch_dtype = None
    if fp16:
        torch_dtype = torch.float16
    elif bf16:
        torch_dtype = torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch_dtype,
        quantization_config=quantization_config,
        device_map=device_map,
    )

    if not load_in_4bit and torch.cuda.is_available():
        model = model.cuda()

    if bool(sft_cfg.get("gradient_checkpointing", True)):
        model.gradient_checkpointing_enable()
        try:
            model.enable_input_require_grads()
        except Exception:
            pass

    try:
        model.config.use_cache = False
    except Exception:
        pass

    if use_lora:
        if LoraConfig is None:
            raise RuntimeError("peft not installed. Please install peft first.")

        if load_in_4bit:
            model = prepare_model_for_kbit_training(model)

        peft_cfg = LoraConfig(
            r=int(sft_cfg.get("lora_r", 16)),
            lora_alpha=int(sft_cfg.get("lora_alpha", 32)),
            lora_dropout=float(sft_cfg.get("lora_dropout", 0.05)),
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "up_proj", "down_proj", "gate_proj",
            ],
        )
        model = get_peft_model(model, peft_cfg)
        model.print_trainable_parameters()

    return model


def print_dataset_stats(ds, name: str):
    n = len(ds)
    if n == 0:
        print(f"[{name}] empty dataset")
        return
    lens = [len(x["input_ids"]) for x in ds]
    truncs = sum(int(x.get("truncated", 0)) for x in ds)
    print(
        f"[{name}] n={n} "
        f"avg_len={sum(lens)/n:.1f} "
        f"max_len={max(lens)} "
        f"truncated={truncs}/{n} ({truncs/n:.2%})"
    )


def main():
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", required=True)
    parser.add_argument("--model_key", choices=["qwen25_math_1p5b", "qwen25_math_7b"], required=True)
    parser.add_argument("--mode", choices=["base", "final"], required=True)
    parser.add_argument("--data_prefix", default=None)
    parser.add_argument("--resume_from_checkpoint", default=None)
    args = parser.parse_args()

    cfg = load_yaml(args.cfg)
    sft_cfg = cfg["sft"]

    print(f"[transformers version] {transformers_version}")

    model_path, train_file, eval_file, output_dir = build_paths(
        cfg,
        args.model_key,
        args.mode,
        data_prefix=args.data_prefix,
    )

    print(f"[model_key] {args.model_key}")
    print(f"[mode] {args.mode}")
    print(f"[model_path] {model_path}")
    print(f"[train_file] {train_file}")
    print(f"[eval_file] {eval_file}")
    print(f"[output_dir] {output_dir}")
    print(f"[cuda_available] {torch.cuda.is_available()}")

    if not os.path.exists(train_file):
        raise FileNotFoundError(f"train_file not found: {train_file}")

    if not os.path.exists(eval_file):
        print(f"[warn] eval_file not found: {eval_file}. Training will continue without validation.")

    os.makedirs(output_dir, exist_ok=True)

    tokenizer = build_tokenizer(model_path)
    model = build_model(model_path, sft_cfg)

    data_files = {"train": train_file}
    if os.path.exists(eval_file):
        data_files["validation"] = eval_file

    raw_ds = load_dataset("json", data_files=data_files)

    max_length = int(sft_cfg.get("max_length", 2048))

    train_ds = raw_ds["train"].map(
        lambda x: build_supervised_example(x, tokenizer, max_length),
        remove_columns=raw_ds["train"].column_names,
    )
    train_ds = train_ds.filter(lambda x: len(x["input_ids"]) > 0 and any(v != -100 for v in x["labels"]))

    eval_ds = None
    if "validation" in raw_ds and len(raw_ds["validation"]) > 0:
        eval_ds = raw_ds["validation"].map(
            lambda x: build_supervised_example(x, tokenizer, max_length),
            remove_columns=raw_ds["validation"].column_names,
        )
        eval_ds = eval_ds.filter(lambda x: len(x["input_ids"]) > 0 and any(v != -100 for v in x["labels"]))

    print_dataset_stats(train_ds, "train")
    if eval_ds is not None:
        print_dataset_stats(eval_ds, "eval")

    max_steps = -1
    if bool(sft_cfg.get("smoke_test", False)):
        max_steps = int(sft_cfg.get("smoke_max_steps", 1))
        print(f"[smoke_test] force max_steps = {max_steps}")

    eval_strategy = "steps" if eval_ds is not None else "no"

    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=int(sft_cfg.get("per_device_train_batch_size", 1)),
        per_device_eval_batch_size=int(sft_cfg.get("per_device_eval_batch_size", 1)),
        gradient_accumulation_steps=int(sft_cfg.get("gradient_accumulation_steps", 16)),
        learning_rate=float(sft_cfg.get("learning_rate", 5e-6)),
        num_train_epochs=float(sft_cfg.get("num_train_epochs", 1.0)),
        warmup_ratio=float(sft_cfg.get("warmup_ratio", 0.05)),
        weight_decay=float(sft_cfg.get("weight_decay", 0.01)),
        lr_scheduler_type=str(sft_cfg.get("lr_scheduler_type", "cosine")),
        max_grad_norm=float(sft_cfg.get("max_grad_norm", 1.0)),
        logging_steps=int(sft_cfg.get("logging_steps", 5)),
        save_steps=int(sft_cfg.get("save_steps", 20)),
        eval_steps=int(sft_cfg.get("eval_steps", 20)),
        save_total_limit=int(sft_cfg.get("save_total_limit", 2)),
        save_strategy="steps",
        logging_strategy="steps",
        eval_strategy=eval_strategy,
        fp16=bool(sft_cfg.get("fp16", False)),
        bf16=bool(sft_cfg.get("bf16", False)),
        gradient_checkpointing=bool(sft_cfg.get("gradient_checkpointing", True)),
        remove_unused_columns=False,
        dataloader_num_workers=0,
        report_to=[],
        max_steps=max_steps,
        optim=str(sft_cfg.get("optim", "paged_adamw_8bit" if sft_cfg.get("load_in_4bit", False) else "adamw_torch")),
        load_best_model_at_end=bool(eval_ds is not None),
        metric_for_best_model="eval_loss" if eval_ds is not None else None,
        greater_is_better=False if eval_ds is not None else None,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        tokenizer=tokenizer,
        data_collator=default_data_collator,
    )

    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"[Done] saved to: {output_dir}")


if __name__ == "__main__":
    main()