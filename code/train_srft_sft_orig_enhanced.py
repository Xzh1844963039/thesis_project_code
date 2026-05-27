#gap_repro/train_srft_sft_orig_enhanced.py
import argparse
import os
import random
from typing import Dict, Any, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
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


def tokenize_example(example, tokenizer, max_length: int, prompt_loss_weight: float):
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

    if len(full_ids) > max_length:
        full_ids = full_ids[:max_length]

    input_ids = full_ids
    attention_mask = [1] * len(input_ids)
    labels = input_ids.copy()

    # token-level weights:
    # prompt/system/user -> prompt_loss_weight
    # assistant answer  -> 1.0
    loss_weights = [1.0] * len(input_ids)

    prompt_len = min(len(prompt_ids), len(input_ids))
    for i in range(prompt_len):
        if prompt_loss_weight <= 0:
            labels[i] = IGNORE_INDEX
            loss_weights[i] = 0.0
        else:
            loss_weights[i] = float(prompt_loss_weight)

    if prompt_len >= len(labels):
        labels = [IGNORE_INDEX] * len(labels)
        loss_weights = [0.0] * len(labels)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "loss_weights": loss_weights,
        "length": len(input_ids),
    }


class WeightedDataCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.pad_token_id = tokenizer.pad_token_id

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)

        input_ids = []
        attention_mask = []
        labels = []
        loss_weights = []

        for f in features:
            seq_len = len(f["input_ids"])
            pad_len = max_len - seq_len

            input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            attention_mask.append(f["attention_mask"] + [0] * pad_len)
            labels.append(f["labels"] + [IGNORE_INDEX] * pad_len)
            loss_weights.append(f["loss_weights"] + [0.0] * pad_len)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "loss_weights": torch.tensor(loss_weights, dtype=torch.float),
        }


class WeightedLossTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        loss_weights = inputs.pop("loss_weights")

        outputs = model(**inputs)
        logits = outputs.logits

        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        shift_weights = loss_weights[..., 1:].contiguous()

        vocab_size = shift_logits.size(-1)
        loss_per_token = F.cross_entropy(
            shift_logits.view(-1, vocab_size),
            shift_labels.view(-1),
            reduction="none",
            ignore_index=IGNORE_INDEX,
        ).view_as(shift_labels)

        valid_mask = (shift_labels != IGNORE_INDEX).float()
        eff_weights = shift_weights * valid_mask

        denom = eff_weights.sum().clamp_min(1e-8)
        loss = (loss_per_token * eff_weights).sum() / denom

        return (loss, outputs) if return_outputs else loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--train_jsonl", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)

    parser.add_argument("--max_length", type=int, default=2560)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=21)
    parser.add_argument("--learning_rate", type=float, default=3e-6)
    parser.add_argument("--num_train_epochs", type=float, default=3.0)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--lr_scheduler_type", type=str, default="cosine")
    parser.add_argument("--logging_steps", type=int, default=5)
    parser.add_argument("--save_steps", type=int, default=50)
    parser.add_argument("--save_total_limit", type=int, default=10)
    parser.add_argument("--dataset_num_proc", type=int, default=8)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--prompt_loss_weight", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--group_by_length", action="store_true")
    parser.add_argument("--deepspeed", type=str, default=None)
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
        lambda x: tokenize_example(x, tokenizer, args.max_length, args.prompt_loss_weight),
        remove_columns=raw_ds.column_names,
        num_proc=args.dataset_num_proc,
        desc="tokenizing",
    )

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
        deepspeed=args.deepspeed,
        seed=args.seed,
    )

    trainer = WeightedLossTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_ds,
        tokenizer=tokenizer,
        data_collator=WeightedDataCollator(tokenizer),
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()