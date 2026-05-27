import os
import json
import argparse
from typing import Dict, List, Optional

import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model, TaskType


class ChatJsonlSFTDataset(Dataset):
    """
    每条数据是 messages（含 system/user/assistant）。
    训练输入使用 tokenizer.apply_chat_template(messages) 得到 full_text。
    labels：mask 掉 assistant 之前的 token，只监督 assistant 输出（#### <answer>）。
    """
    def __init__(self, tokenizer, path: str, max_input_len: int):
        self.tok = tokenizer
        self.max_input_len = max_input_len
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
        msgs = ex.get("messages", [])
        if not isinstance(msgs, list) or len(msgs) < 3:
            raise ValueError("Each example must have messages=[system,user,assistant].")

        # prompt-only：去掉最后的 assistant
        prompt_msgs = msgs[:-1]
        full_msgs = msgs

        prompt_text = self.tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        full_text = self.tok.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)

        enc_prompt = self.tok(prompt_text, return_tensors="pt", truncation=True, max_length=self.max_input_len)
        enc_full = self.tok(full_text, return_tensors="pt", truncation=True, max_length=self.max_input_len)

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
    p.add_argument("--out_dir", required=True)

    # 训练超参（本地 CPU 友好）
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=5e-5)          # ✅ 更保守，避免小数据把模型拉坏
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--max_input_len", type=int, default=768)  # ✅ 本地 CPU 建议 <1024
    p.add_argument("--save_steps", type=int, default=200)

    # LoRA 超参（更不容易过拟合）
    p.add_argument("--lora_r", type=int, default=8)
    p.add_argument("--lora_alpha", type=int, default=16)
    p.add_argument("--lora_dropout", type=float, default=0.05)

    p.add_argument("--fp16", action="store_true")
    p.add_argument("--bf16", action="store_true")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model_path, use_fast=True, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    dtype = torch.float16 if args.fp16 else (torch.bfloat16 if args.bf16 else None)

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        device_map="auto" if torch.cuda.is_available() else None,
        torch_dtype=dtype if dtype is not None else "auto",
        trust_remote_code=True,
    )

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    train_ds = ChatJsonlSFTDataset(tok, args.train_jsonl, max_input_len=args.max_input_len)

    train_args = TrainingArguments(
        output_dir=args.out_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        logging_steps=10,
        save_steps=args.save_steps,
        save_total_limit=2,
        report_to="none",
        fp16=args.fp16,
        bf16=args.bf16,
        dataloader_pin_memory=torch.cuda.is_available(),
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
