#gap_repro/train_srft_sft_packed.py
import argparse
import os
import random
from typing import Dict, Any, List

import numpy as np
import torch
from datasets import load_dataset, Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    default_data_collator,
)

IGNORE_INDEX = -100


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_messages(question: str, answer: str):
    system_prompt = "Please reason step by step, and put your final answer within \\boxed{}."
    prompt_messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Question: {question.strip()}"},
    ]
    full_messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Question: {question.strip()}"},
        {"role": "assistant", "content": f"Answer: {answer.strip()}"},
    ]
    return prompt_messages, full_messages


def tokenize_example(example, tokenizer, max_length: int):
    question = example["question"]
    answer = example["answer"]

    prompt_messages, full_messages = build_messages(question, answer)

    prompt_ids = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=True,
        add_generation_prompt=True,
    )
    full_ids = tokenizer.apply_chat_template(
        full_messages,
        tokenize=True,
        add_generation_prompt=False,
    )

    # 这里先不过滤样本，不改训练集语义
    if len(full_ids) > max_length:
        full_ids = full_ids[:max_length]

    attention_mask = [1] * len(full_ids)
    labels = full_ids.copy()

    prompt_len = min(len(prompt_ids), len(full_ids))
    for i in range(prompt_len):
        labels[i] = IGNORE_INDEX

    if prompt_len >= len(labels):
        labels = [IGNORE_INDEX] * len(labels)

    return {
        "input_ids": full_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "seq_len": len(full_ids),
    }


def pack_tokenized_dataset(tokenized_ds: Dataset, max_length: int) -> Dataset:
    packed_rows: List[Dict[str, Any]] = []

    cur_input_ids: List[int] = []
    cur_labels: List[int] = []

    for ex in tokenized_ds:
        ex_input_ids = ex["input_ids"]
        ex_labels = ex["labels"]

        if len(ex_input_ids) == 0:
            continue

        # 如果当前 pack 放不下，就先落盘一个 block
        if len(cur_input_ids) + len(ex_input_ids) > max_length:
            if len(cur_input_ids) > 0:
                packed_rows.append(
                    {
                        "input_ids": cur_input_ids,
                        "attention_mask": [1] * len(cur_input_ids),
                        "labels": cur_labels,
                    }
                )
            cur_input_ids = []
            cur_labels = []

        # 如果单条样本本身就 >= max_length，直接截成一个 block（保持和原脚本一致）
        if len(ex_input_ids) >= max_length:
            packed_rows.append(
                {
                    "input_ids": ex_input_ids[:max_length],
                    "attention_mask": [1] * max_length,
                    "labels": ex_labels[:max_length],
                }
            )
            cur_input_ids = []
            cur_labels = []
            continue

        cur_input_ids.extend(ex_input_ids)
        cur_labels.extend(ex_labels)

    if len(cur_input_ids) > 0:
        packed_rows.append(
            {
                "input_ids": cur_input_ids,
                "attention_mask": [1] * len(cur_input_ids),
                "labels": cur_labels,
            }
        )

    return Dataset.from_list(packed_rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--train_jsonl", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)

    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=12)
    parser.add_argument("--learning_rate", type=float, default=7e-6)
    parser.add_argument("--num_train_epochs", type=float, default=5.0)
    parser.add_argument("--warmup_ratio", type=float, default=0.08)
    parser.add_argument("--lr_scheduler_type", type=str, default="cosine")
    parser.add_argument("--logging_steps", type=int, default=5)
    parser.add_argument("--save_steps", type=int, default=100)
    parser.add_argument("--save_total_limit", type=int, default=3)
    parser.add_argument("--dataset_num_proc", type=int, default=8)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deepspeed", type=str, default=None)

    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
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

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        torch_dtype=dtype,
    )

    if len(tokenizer) != model.get_input_embeddings().weight.size(0):
        model.resize_token_embeddings(len(tokenizer))

    model.config.use_cache = False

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

    orig_examples = len(tokenized_ds)
    packed_ds = pack_tokenized_dataset(tokenized_ds, args.max_length)
    packed_examples = len(packed_ds)

    total_orig_tokens = sum(tokenized_ds["seq_len"])
    total_packed_tokens = sum(len(x) for x in packed_ds["input_ids"])

    print("=" * 80)
    print(f"orig examples      : {orig_examples}")
    print(f"packed examples    : {packed_examples}")
    print(f"total orig tokens  : {total_orig_tokens}")
    print(f"total packed tokens: {total_packed_tokens}")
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
        evaluation_strategy="no",
        save_strategy="steps",
        seed=args.seed,
        deepspeed=args.deepspeed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=packed_ds,
        tokenizer=tokenizer,
        data_collator=default_data_collator,
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()