#gap_repro/train_srft_sft_packed_eos_zero3_init_7b.py
# -*- coding: utf-8 -*-
"""
7B dedicated ZeRO-3 init training script for packed+eos full SFT.

Core idea:
- DO NOT use Trainer/Accelerate prepare(model, optimizer)
- Create HfDeepSpeedConfig BEFORE from_pretrained
- Initialize DeepSpeed directly and run a manual training loop

This is designed specifically to avoid the previous failure pattern:
deepspeed.initialize -> self.module.to(self.device)

It keeps:
- packed + eos training
- completion-style supervision (only assistant answer tokens have loss)
"""

import argparse
import json
import math
import os
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Any

import torch
import deepspeed
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    get_cosine_schedule_with_warmup,
)
from transformers.integrations import HfDeepSpeedConfig


SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."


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


def ensure_eos(ids: List[int], eos_id: int) -> List[int]:
    if len(ids) == 0 or ids[-1] != eos_id:
        ids = ids + [eos_id]
    return ids


def build_one_example(tokenizer, question: str, answer: str, max_single_len: int) -> Dict[str, List[int]]:
    messages_prompt = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Question: {question}"},
    ]
    messages_full = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Question: {question}"},
        {"role": "assistant", "content": f"Answer:\n{answer}"},
    ]

    if hasattr(tokenizer, "apply_chat_template"):
        prompt_ids = tokenizer.apply_chat_template(
            messages_prompt,
            tokenize=True,
            add_generation_prompt=True,
        )
        full_ids = tokenizer.apply_chat_template(
            messages_full,
            tokenize=True,
            add_generation_prompt=False,
        )
    else:
        prompt_text = (
            f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\nQuestion: {question}<|im_end|>\n"
            f"<|im_start|>assistant\nAnswer:\n"
        )
        full_text = prompt_text + answer
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False).input_ids
        full_ids = tokenizer(full_text, add_special_tokens=False).input_ids

    full_ids = ensure_eos(full_ids, tokenizer.eos_token_id)

    if len(full_ids) > max_single_len:
        full_ids = full_ids[:max_single_len]

    prompt_len = min(len(prompt_ids), len(full_ids))
    labels = [-100] * prompt_len + full_ids[prompt_len:]
    labels = labels[:len(full_ids)]

    return {"input_ids": full_ids, "labels": labels}


def pack_examples(examples: List[Dict[str, List[int]]], pack_len: int, eos_id: int):
    packed = []
    cur_input, cur_labels = [], []
    total_orig_tokens = 0

    for ex in examples:
        ids = ex["input_ids"]
        labs = ex["labels"]
        total_orig_tokens += len(ids)

        if len(ids) > pack_len:
            ids = ids[:pack_len]
            labs = labs[:pack_len]

        if len(cur_input) + len(ids) <= pack_len:
            cur_input.extend(ids)
            cur_labels.extend(labs)
        else:
            pad_n = pack_len - len(cur_input)
            if pad_n > 0:
                cur_input.extend([eos_id] * pad_n)
                cur_labels.extend([-100] * pad_n)
            packed.append({"input_ids": cur_input, "labels": cur_labels})
            cur_input, cur_labels = ids[:], labs[:]

    if cur_input:
        pad_n = pack_len - len(cur_input)
        if pad_n > 0:
            cur_input.extend([eos_id] * pad_n)
            cur_labels.extend([-100] * pad_n)
        packed.append({"input_ids": cur_input, "labels": cur_labels})

    return packed, total_orig_tokens


class PackedDataset(Dataset):
    def __init__(self, packed_rows: List[Dict[str, List[int]]]):
        self.rows = packed_rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        x = self.rows[idx]
        return {
            "input_ids": torch.tensor(x["input_ids"], dtype=torch.long),
            "labels": torch.tensor(x["labels"], dtype=torch.long),
            "attention_mask": torch.ones(len(x["input_ids"]), dtype=torch.long),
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--train_jsonl", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--deepspeed_config", required=True)
    ap.add_argument("--max_length", type=int, default=2048)
    ap.add_argument("--max_samples", type=int, default=-1)
    ap.add_argument("--per_device_train_batch_size", type=int, default=1)
    ap.add_argument("--gradient_accumulation_steps", type=int, default=12)
    ap.add_argument("--learning_rate", type=float, default=5e-6)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--num_train_epochs", type=int, default=3)
    ap.add_argument("--warmup_ratio", type=float, default=0.08)
    ap.add_argument("--save_steps", type=int, default=100)
    ap.add_argument("--logging_steps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trust_remote_code", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    deepspeed.init_distributed()
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    with open(args.deepspeed_config, "r", encoding="utf-8") as f:
        ds_config = json.load(f)

    ds_config["train_micro_batch_size_per_gpu"] = args.per_device_train_batch_size
    ds_config["gradient_accumulation_steps"] = args.gradient_accumulation_steps
    ds_config["gradient_clipping"] = ds_config.get("gradient_clipping", 1.0)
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

    # Key step: create DS HF config BEFORE model load
    dschf = HfDeepSpeedConfig(ds_config)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=args.trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    rows = load_jsonl(args.train_jsonl, max_samples=args.max_samples)
    examples = []
    for row in rows:
        q = get_question(row)
        a = get_answer(row)
        examples.append(build_one_example(tokenizer, q, a, args.max_length))

    packed_rows, total_orig_tokens = pack_examples(
        examples,
        pack_len=args.max_length,
        eos_id=tokenizer.eos_token_id,
    )

    log0("=" * 80, rank)
    log0(f"orig examples      : {len(examples)}", rank)
    log0(f"packed examples    : {len(packed_rows)}", rank)
    log0(f"total orig tokens  : {total_orig_tokens}", rank)
    log0(f"total packed tokens: {sum(len(x['input_ids']) for x in packed_rows)}", rank)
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

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        trust_remote_code=args.trust_remote_code,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        use_cache=False,
    )
    model.config.use_cache = False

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
