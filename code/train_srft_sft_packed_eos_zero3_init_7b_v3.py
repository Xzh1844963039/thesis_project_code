#gap_repro/train_srft_sft_packed_eos_zero3_init_7b_v3.py
# -*- coding: utf-8 -*-
"""
7B dedicated ZeRO-3 init training script for packed+eos full SFT (v2).

Changes vs v1:
- align more closely with user's original train_srft_sft_packed_eos.py
- remove low_cpu_mem_usage=True because it is incompatible with DeepSpeed ZeRO-3
- keep HfDeepSpeedConfig BEFORE from_pretrained
- avoid Trainer / Accelerate prepare(model, optimizer)
- use manual DeepSpeed training loop
"""

import argparse
import json
import math
import os
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Any

import numpy as np
import torch
import deepspeed
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    get_cosine_schedule_with_warmup,
)
from transformers.integrations import HfDeepSpeedConfig

IGNORE_INDEX = -100


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def log0(msg: str, rank: int):
    if rank == 0:
        print(msg, flush=True)


def load_jsonl(path: str, max_samples: int = -1) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if max_samples > 0 and len(rows) >= max_samples:
                break
    return rows


def get_question(row: Dict[str, Any]) -> str:
    for k in ["question", "problem", "prompt", "instruction", "input"]:
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    raise ValueError(f"Cannot find question/problem field in row keys={list(row.keys())}")


def get_answer(row: Dict[str, Any]) -> str:
    for k in ["answer", "solution", "cot", "response", "output"]:
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    raise ValueError(f"Cannot find answer/solution field in row keys={list(row.keys())}")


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


def tokenize_example(tokenizer, question: str, answer: str, max_length: int):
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

    eos_id = tokenizer.eos_token_id
    if eos_id is not None and (len(full_ids) == 0 or full_ids[-1] != eos_id):
        full_ids = full_ids + [eos_id]

    if len(full_ids) > max_length:
        full_ids = full_ids[:max_length]

    labels = full_ids.copy()
    prompt_len = min(len(prompt_ids), len(full_ids))
    for i in range(prompt_len):
        labels[i] = IGNORE_INDEX
    if prompt_len >= len(labels):
        labels = [IGNORE_INDEX] * len(labels)

    return {
        "input_ids": full_ids,
        "labels": labels,
        "seq_len": len(full_ids),
    }


def pack_tokenized_examples(tokenized_rows: List[Dict[str, Any]], max_length: int, eos_id: int):
    packed_rows: List[Dict[str, Any]] = []
    cur_input_ids: List[int] = []
    cur_labels: List[int] = []

    def flush_current():
        nonlocal cur_input_ids, cur_labels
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

    for ex in tokenized_rows:
        ex_input_ids = ex["input_ids"]
        ex_labels = ex["labels"]

        if len(ex_input_ids) == 0:
            continue

        boundary_ids = []
        boundary_labels = []
        if len(cur_input_ids) > 0 and eos_id is not None and cur_input_ids[-1] != eos_id:
            boundary_ids = [eos_id]
            boundary_labels = [eos_id]

        if len(cur_input_ids) + len(boundary_ids) + len(ex_input_ids) > max_length:
            flush_current()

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

        if len(cur_input_ids) > 0 and eos_id is not None and cur_input_ids[-1] != eos_id:
            cur_input_ids.extend(boundary_ids)
            cur_labels.extend(boundary_labels)

        cur_input_ids.extend(ex_input_ids)
        cur_labels.extend(ex_labels)

    flush_current()
    return packed_rows


class PackedDataset(Dataset):
    def __init__(self, rows: List[Dict[str, Any]]):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        x = self.rows[idx]
        return {
            "input_ids": torch.tensor(x["input_ids"], dtype=torch.long),
            "labels": torch.tensor(x["labels"], dtype=torch.long),
            "attention_mask": torch.tensor(x["attention_mask"], dtype=torch.long),
        }


@dataclass
class Collator:
    def __call__(self, features):
        return {
            "input_ids": torch.stack([f["input_ids"] for f in features], dim=0),
            "labels": torch.stack([f["labels"] for f in features], dim=0),
            "attention_mask": torch.stack([f["attention_mask"] for f in features], dim=0),
        }


def save_json(obj: Dict[str, Any], path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--train_jsonl", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--deepspeed_config", required=True)

    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--max_samples", type=int, default=-1)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=12)
    parser.add_argument("--learning_rate", type=float, default=5e-6)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--warmup_ratio", type=float, default=0.08)
    parser.add_argument("--save_steps", type=int, default=100)
    parser.add_argument("--logging_steps", type=int, default=5)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trust_remote_code", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    deepspeed.init_distributed()
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    set_seed(args.seed)

    with open(args.deepspeed_config, "r", encoding="utf-8") as f:
        ds_config = json.load(f)

    ds_config["train_micro_batch_size_per_gpu"] = int(args.per_device_train_batch_size)
    ds_config["gradient_accumulation_steps"] = int(args.gradient_accumulation_steps)
    ds_config["train_batch_size"] = int(args.per_device_train_batch_size) * int(args.gradient_accumulation_steps) * int(world_size)
    ds_config["gradient_clipping"] = float(ds_config.get("gradient_clipping", args.max_grad_norm))
    ds_config["bf16"] = {"enabled": True}

    if "optimizer" not in ds_config:
        ds_config["optimizer"] = {
            "type": "AdamW",
            "params": {
                "lr": args.learning_rate,
                "betas": [0.9, 0.95],
                "eps": 1e-8,
                "weight_decay": args.weight_decay,
            },
        }

    # Must be created BEFORE model loading for ZeRO-3 integration
    dschf = HfDeepSpeedConfig(ds_config)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=args.trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    dtype = torch.bfloat16

    # NOTE:
    # Do NOT set low_cpu_mem_usage=True here.
    # Your previous run failed exactly because Transformers forbids it with ZeRO-3.
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        trust_remote_code=args.trust_remote_code,
        torch_dtype=dtype,
    )

    if len(tokenizer) != model.get_input_embeddings().weight.size(0):
        model.resize_token_embeddings(len(tokenizer))

    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id
    if tokenizer.eos_token_id is not None:
        model.config.eos_token_id = tokenizer.eos_token_id

    try:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        model.gradient_checkpointing_enable()

    raw_rows = load_jsonl(args.train_jsonl, max_samples=args.max_samples)
    tokenized_rows = [
        tokenize_example(tokenizer, get_question(row), get_answer(row), args.max_length)
        for row in raw_rows
    ]

    packed_rows = pack_tokenized_examples(
        tokenized_rows,
        args.max_length,
        tokenizer.eos_token_id,
    )

    total_orig_tokens = sum(x["seq_len"] for x in tokenized_rows)
    total_packed_tokens = sum(len(x["input_ids"]) for x in packed_rows)

    log0("=" * 80, rank)
    log0(f"orig examples      : {len(tokenized_rows)}", rank)
    log0(f"packed examples    : {len(packed_rows)}", rank)
    log0(f"total orig tokens  : {total_orig_tokens}", rank)
    log0(f"total packed tokens: {total_packed_tokens}", rank)
    log0(f"eos_token_id       : {tokenizer.eos_token_id}", rank)
    log0("=" * 80, rank)

    dataset = PackedDataset(packed_rows)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed)
    dataloader = DataLoader(
        dataset,
        batch_size=args.per_device_train_batch_size,
        sampler=sampler,
        collate_fn=Collator(),
        num_workers=0,
        pin_memory=True,
        drop_last=False,
    )

    from deepspeed.ops.adam import DeepSpeedCPUAdam, FusedAdam

    use_cpu_offload = (
        ds_config.get("zero_optimization", {})
        .get("offload_optimizer", {})
        .get("device", "")
        .lower()
        == "cpu"
    )

    if use_cpu_offload:
        optimizer = DeepSpeedCPUAdam(
            model.parameters(),
            lr=args.learning_rate,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=args.weight_decay,
        )
    else:
        optimizer = FusedAdam(
            model.parameters(),
            lr=args.learning_rate,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=args.weight_decay,
        )

    updates_per_epoch = math.ceil(len(dataloader) / args.gradient_accumulation_steps)
    total_update_steps = updates_per_epoch * args.num_train_epochs
    warmup_steps = int(total_update_steps * args.warmup_ratio)

    scheduler = get_cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_update_steps,
    )

    model_engine, optimizer, _, scheduler = deepspeed.initialize(
        model=model,
        optimizer=optimizer,
        args=None,
        lr_scheduler=scheduler,
        config=ds_config,
    )

    global_step = 0
    model_engine.train()
    start_time = time.time()

    for epoch in range(args.num_train_epochs):
        sampler.set_epoch(epoch)
        epoch_loss = 0.0
        step_in_epoch = 0

        for batch in dataloader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            outputs = model_engine(**batch)
            loss = outputs.loss

            model_engine.backward(loss)
            model_engine.step()

            epoch_loss += loss.item()
            step_in_epoch += 1

            if model_engine.is_gradient_accumulation_boundary():
                global_step += 1

            if rank == 0 and step_in_epoch % args.logging_steps == 0:
                avg_loss = epoch_loss / step_in_epoch
                lr = scheduler.get_last_lr()[0] if scheduler is not None else args.learning_rate
                elapsed = time.time() - start_time
                print(
                    f"[epoch {epoch+1}/{args.num_train_epochs}] "
                    f"step={step_in_epoch}/{len(dataloader)} "
                    f"global_step={global_step}/{total_update_steps} "
                    f"loss={avg_loss:.4f} lr={lr:.8f} elapsed={elapsed/60:.1f}m",
                    flush=True,
                )

            if rank == 0 and global_step > 0 and global_step % args.save_steps == 0 and model_engine.is_gradient_accumulation_boundary():
                ckpt_dir = os.path.join(args.output_dir, f"checkpoint-step{global_step}")
                os.makedirs(ckpt_dir, exist_ok=True)
                model_engine.save_checkpoint(ckpt_dir)
                try:
                    ok = model_engine.save_16bit_model(ckpt_dir, save_filename="pytorch_model.bin")
                    print(f"[save] 16bit gathered model export success={ok} -> {ckpt_dir}", flush=True)
                    tokenizer.save_pretrained(ckpt_dir)
                except Exception as e:
                    print(f"[warn] save_16bit_model failed at step {global_step}: {repr(e)}", flush=True)

        if rank == 0:
            avg_epoch_loss = epoch_loss / max(1, step_in_epoch)
            print(f"[epoch done] epoch={epoch+1} avg_loss={avg_epoch_loss:.4f}", flush=True)

    if rank == 0:
        save_json(
            {
                "model_path": args.model_path,
                "train_jsonl": args.train_jsonl,
                "max_length": args.max_length,
                "per_device_train_batch_size": args.per_device_train_batch_size,
                "gradient_accumulation_steps": args.gradient_accumulation_steps,
                "learning_rate": args.learning_rate,
                "num_train_epochs": args.num_train_epochs,
                "warmup_ratio": args.warmup_ratio,
                "world_size": world_size,
                "seed": args.seed,
            },
            os.path.join(args.output_dir, "run_config.json"),
        )

    model_engine.save_checkpoint(args.output_dir)
    if rank == 0:
        try:
            ok = model_engine.save_16bit_model(args.output_dir, save_filename="pytorch_model.bin")
            print(f"[final save] 16bit gathered model export success={ok}", flush=True)
            tokenizer.save_pretrained(args.output_dir)
        except Exception as e:
            print(f"[warn] final save_16bit_model failed: {repr(e)}", flush=True)

    deepspeed.comm.barrier()
    if rank == 0:
        print("Training finished.", flush=True)


if __name__ == "__main__":
    main()
