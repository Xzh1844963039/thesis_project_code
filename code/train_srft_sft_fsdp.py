#gap_repro/train_srft_sft_fsdp.py
import argparse
import os

import torch
from datasets import load_dataset
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    default_data_collator,
)


def tokenize_example(example, tokenizer, max_length: int):
    text = example["text"]
    enc = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        padding=False,
        add_special_tokens=False,
    )
    input_ids = enc["input_ids"]
    attention_mask = enc["attention_mask"]
    labels = input_ids.copy()

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--train_jsonl", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)

    parser.add_argument("--max_length", type=int, default=8192)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=5e-6)
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--logging_steps", type=int, default=5)
    parser.add_argument("--save_steps", type=int, default=200)
    parser.add_argument("--save_total_limit", type=int, default=2)
    parser.add_argument("--rope_theta", type=float, default=40000.0)

    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    dtype = (
        torch.bfloat16 if args.bf16
        else (torch.float16 if args.fp16 else torch.float32)
    )

    config = AutoConfig.from_pretrained(
        args.model_path,
        trust_remote_code=True,
    )
    if hasattr(config, "rope_theta"):
        config.rope_theta = args.rope_theta
    if hasattr(config, "max_position_embeddings"):
        config.max_position_embeddings = max(
            int(getattr(config, "max_position_embeddings", 0)),
            args.max_length,
        )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        config=config,
        trust_remote_code=True,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )

    if hasattr(model.config, "rope_theta"):
        model.config.rope_theta = args.rope_theta
    if hasattr(model.config, "max_position_embeddings"):
        model.config.max_position_embeddings = max(
            int(getattr(model.config, "max_position_embeddings", 0)),
            args.max_length,
        )

    model.config.use_cache = False

    # 关键修复：
    # 用 FSDP 自己的 activation checkpointing，不再调用 model.gradient_checkpointing_enable()
    fsdp_config = {
        "fsdp_backward_prefetch": "backward_pre",
        "fsdp_forward_prefetch": False,
        "fsdp_cpu_ram_efficient_loading": True,
        "fsdp_offload_params": False,
        "activation_checkpointing": bool(args.gradient_checkpointing),
        "use_orig_params": True,
    }

    raw_ds = load_dataset("json", data_files=args.train_jsonl)["train"]
    tokenized_ds = raw_ds.map(
        lambda x: tokenize_example(x, tokenizer, args.max_length),
        remove_columns=raw_ds.column_names,
        desc="tokenizing",
    )

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        overwrite_output_dir=True,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="linear",
        warmup_ratio=args.warmup_ratio,
        num_train_epochs=args.num_train_epochs,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        bf16=args.bf16,
        fp16=args.fp16,
        # 关键修复：
        # 这里必须关掉，避免和 fsdp_config["activation_checkpointing"] 冲突
        gradient_checkpointing=False,
        dataloader_num_workers=0,
        report_to="none",
        ddp_find_unused_parameters=False,
        optim="adamw_torch",
        fsdp="full_shard auto_wrap",
        fsdp_config=fsdp_config,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_ds,
        tokenizer=tokenizer,
        data_collator=default_data_collator,
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    model.config.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()