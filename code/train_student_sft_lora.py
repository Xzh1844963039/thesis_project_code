# train_student_sft_lora.py
import os
import json
import argparse
from typing import Dict, List

import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model, TaskType


class JsonlSFTDataset(Dataset):
    """
    full_text = prompt + " " + answer
    labels: prompt 部分 mask=-100，只监督 answer
    """
    def __init__(self, tokenizer, path: str, max_source_len: int, max_target_len: int):
        self.tokenizer = tokenizer
        self.max_source_len = max_source_len
        self.max_target_len = max_target_len
        self.rows: List[Dict] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                self.rows.append(json.loads(line))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ex = self.rows[idx]
        prompt = (ex["prompt"] or "").strip()
        answer = (ex["answer"] or "").strip()
        full_text = prompt + " " + answer

        enc_prompt = self.tokenizer(
            prompt,
            truncation=True,
            max_length=self.max_source_len,
            add_special_tokens=True,
            return_tensors="pt",
        )
        enc_full = self.tokenizer(
            full_text,
            truncation=True,
            max_length=self.max_source_len + self.max_target_len,
            add_special_tokens=True,
            return_tensors="pt",
        )

        input_ids = enc_full["input_ids"][0]
        attention_mask = enc_full["attention_mask"][0]

        labels = input_ids.clone()
        ctx_len = enc_prompt["input_ids"].shape[1]
        ctx_len = min(ctx_len, labels.shape[0])
        labels[:ctx_len] = -100

        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def collate_fn(batch, pad_id: int):
    max_len = max(x["input_ids"].shape[0] for x in batch)

    def pad_1d(x, val):
        if x.shape[0] >= max_len:
            return x
        pad = torch.full((max_len - x.shape[0],), val, dtype=x.dtype)
        return torch.cat([x, pad], dim=0)

    input_ids = torch.stack([pad_1d(x["input_ids"], pad_id) for x in batch], dim=0)
    attention_mask = torch.stack([pad_1d(x["attention_mask"], 0) for x in batch], dim=0)
    labels = torch.stack([pad_1d(x["labels"], -100) for x in batch], dim=0)
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--train_jsonl", required=True)
    p.add_argument("--dev_jsonl", required=False)  # 老版本不 eval，这个参数留着不强制
    p.add_argument("--out_dir", required=True)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--max_source_len", type=int, default=1024)
    p.add_argument("--max_target_len", type=int, default=64)
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--save_steps", type=int, default=200)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model_path, use_fast=True, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # dtype 兼容：新 transformers 推荐 dtype，但旧版也兼容 torch_dtype
    dtype = torch.float16 if args.fp16 else (torch.bfloat16 if args.bf16 else None)

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        device_map="auto" if torch.cuda.is_available() else None,
        torch_dtype=dtype if dtype is not None else "auto",
        trust_remote_code=True,
    )

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    train_ds = JsonlSFTDataset(tok, args.train_jsonl, args.max_source_len, args.max_target_len)

    # ✅ 关键：不传 evaluation_strategy / eval_steps（兼容老 transformers）
    train_args = TrainingArguments(
        output_dir=args.out_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        logging_steps=20,
        save_steps=args.save_steps,
        save_total_limit=2,
        report_to="none",
        fp16=args.fp16,
        bf16=args.bf16,
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        data_collator=lambda b: collate_fn(b, tok.pad_token_id),
    )

    trainer.train()
    trainer.save_model(args.out_dir)
    tok.save_pretrained(args.out_dir)


if __name__ == "__main__":
    main()
