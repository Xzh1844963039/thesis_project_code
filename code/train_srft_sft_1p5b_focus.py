#gap_repro/train_srft_sft_1p5b_focus.py
import argparse
import os
import random
from typing import Dict, Any, List

import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

IGNORE_INDEX = -100
SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_messages(question: str, answer: str):
    prompt_messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Question: {question.strip()}"},
    ]
    full_messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Question: {question.strip()}"},
        {"role": "assistant", "content": f"Answer: {answer.strip()}"},
    ]
    return prompt_messages, full_messages


def tokenize_example(example: Dict[str, Any], tokenizer, max_length: int):
    question = (example.get("question") or "").strip()
    answer = (example.get("answer") or "").strip()

    prompt_messages, full_messages = build_messages(question, answer)

    # 只用于确定 prompt 边界
    prompt_ids = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=True,
        add_generation_prompt=True,
    )

    # 真正训练的完整样本
    full_ids = tokenizer.apply_chat_template(
        full_messages,
        tokenize=True,
        add_generation_prompt=False,
    )

    # 显式补 eos，尽量让 completion 收尾更稳定
    if tokenizer.eos_token_id is not None:
        if len(full_ids) == 0 or full_ids[-1] != tokenizer.eos_token_id:
            full_ids = full_ids + [tokenizer.eos_token_id]

    # 关键改动：超长样本直接丢弃，不再硬截断
    if len(full_ids) > max_length:
        return {
            "input_ids": [],
            "attention_mask": [],
            "labels": [],
            "length": 0,
            "keep": False,
        }

    input_ids = full_ids
    attention_mask = [1] * len(input_ids)
    labels = input_ids.copy()

    prompt_len = min(len(prompt_ids), len(input_ids))
    for i in range(prompt_len):
        labels[i] = IGNORE_INDEX

    # 如果整个样本几乎都被 prompt 占满，也丢掉
    if prompt_len >= len(labels):
        return {
            "input_ids": [],
            "attention_mask": [],
            "labels": [],
            "length": 0,
            "keep": False,
        }

    # assistant 监督 token 太少也丢掉
    valid_answer_tokens = sum(1 for x in labels if x != IGNORE_INDEX)
    if valid_answer_tokens < 32:
        return {
            "input_ids": [],
            "attention_mask": [],
            "labels": [],
            "length": 0,
            "keep": False,
        }

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "length": len(input_ids),
        "keep": True,
    }


class DataCollatorForCausalLMPad:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.pad_token_id = tokenizer.pad_token_id

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)

        input_ids = []
        attention_mask = []
        labels = []

        for f in features:
            seq_len = len(f["input_ids"])
            pad_len = max_len - seq_len

            input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            attention_mask.append(f["attention_mask"] + [0] * pad_len)
            labels.append(f["labels"] + [IGNORE_INDEX] * pad_len)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--train_jsonl", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)

    parser.add_argument("--max_length", type=int, default=2560)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=5e-6)
    parser.add_argument("--num_train_epochs", type=float, default=4.0)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--lr_scheduler_type", type=str, default="cosine")
    parser.add_argument("--logging_steps", type=int, default=5)
    parser.add_argument("--save_steps", type=int, default=100)
    parser.add_argument("--save_total_limit", type=int, default=3)
    parser.add_argument("--dataset_num_proc", type=int, default=8)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--group_by_length", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=True,
    )

    # 尽量稳一点：优先保留 tokenizer 自己的 eos；pad 缺失时回退到 eos
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({"pad_token": "<|pad|>"})

    tokenizer.padding_side = "right"

    dtype = (
        torch.bfloat16 if args.bf16
        else (torch.float16 if args.fp16 else torch.float32)
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        torch_dtype=dtype,
    )

    if len(tokenizer) != model.get_input_embeddings().weight.size(0):
        model.resize_token_embeddings(len(tokenizer))

    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id
    if tokenizer.eos_token_id is not None:
        model.config.eos_token_id = tokenizer.eos_token_id

    if args.gradient_checkpointing:
        try:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except TypeError:
            model.gradient_checkpointing_enable()

    raw_ds = load_dataset("json", data_files=args.train_jsonl)["train"]

    tokenized_ds = raw_ds.map(
        lambda x: tokenize_example(x, tokenizer, args.max_length),
        remove_columns=raw_ds.column_names,
        num_proc=args.dataset_num_proc,
        desc="tokenizing",
    )

    before_cnt = len(tokenized_ds)
    tokenized_ds = tokenized_ds.filter(lambda x: x["keep"], num_proc=args.dataset_num_proc)
    after_cnt = len(tokenized_ds)

    print("=" * 80)
    print(f"total raw samples   : {before_cnt}")
    print(f"kept train samples  : {after_cnt}")
    print(f"dropped samples     : {before_cnt - after_cnt}")
    print("=" * 80)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        overwrite_output_dir=True,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type=args.lr_scheduler_type,
        warmup_ratio=args.warmup_ratio,
        num_train_epochs=args.num_train_epochs,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        bf16=args.bf16,
        fp16=args.fp16,
        gradient_checkpointing=args.gradient_checkpointing,
        dataloader_num_workers=0,
        report_to="none",
        ddp_find_unused_parameters=False,
        optim="adamw_torch",
        max_grad_norm=args.max_grad_norm,
        weight_decay=args.weight_decay,
        remove_unused_columns=False,
        group_by_length=args.group_by_length,
        length_column_name="length" if args.group_by_length else None,
        evaluation_strategy="no",
        save_strategy="steps",
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_ds,
        tokenizer=tokenizer,
        data_collator=DataCollatorForCausalLMPad(tokenizer),
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()