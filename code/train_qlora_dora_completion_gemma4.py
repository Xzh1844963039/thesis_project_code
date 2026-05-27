#gap_repro/train_qlora_dora_completion_gemma4.py
import argparse
import os
from typing import Dict, List

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

ASSISTANT_PREFIX = "<|im_start|>assistant\nAnswer:"


def convert_text_record_to_messages(text: str) -> Dict:
    """
    Convert the existing Qwen-style packed text sample into a messages list
    that Gemma 4 + TRL can consume.
    """
    system_prefix = "<|im_start|>system\n"
    user_prefix = "<|im_start|>user\n"
    assistant_prefix = "<|im_start|>assistant\nAnswer:"
    end_token = "<|im_end|>"

    system_content = "Please reason step by step, and put your final answer within \\boxed{}."
    user_content = ""
    assistant_content = ""

    try:
        if system_prefix in text and user_prefix in text:
            s0 = text.find(system_prefix) + len(system_prefix)
            s1 = text.find(end_token, s0)
            if s1 != -1:
                parsed_system = text[s0:s1].strip()
                if parsed_system:
                    system_content = parsed_system

        if user_prefix in text and assistant_prefix in text:
            u0 = text.find(user_prefix) + len(user_prefix)
            u1 = text.find(end_token, u0)
            if u1 != -1:
                user_content = text[u0:u1].strip()

        if assistant_prefix in text:
            a0 = text.find(assistant_prefix) + len(assistant_prefix)
            a1 = text.find(end_token, a0)
            if a1 == -1:
                assistant_content = text[a0:].strip()
            else:
                assistant_content = text[a0:a1].strip()
    except Exception:
        pass

    if not user_content:
        prefix_pos = text.find(ASSISTANT_PREFIX)
        if prefix_pos != -1:
            user_content = text[:prefix_pos].strip()
            assistant_content = text[prefix_pos + len(ASSISTANT_PREFIX):].strip()
        else:
            user_content = text.strip()
            assistant_content = ""

    return {
        "messages": [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ]
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--train_jsonl", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)

    parser.add_argument("--max_length", type=int, default=3072)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--logging_steps", type=int, default=5)
    parser.add_argument("--save_steps", type=int, default=200)

    parser.add_argument("--lora_r", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=128)
    parser.add_argument("--lora_dropout", type=float, default=0.05)

    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--use_dora", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    compute_dtype = torch.bfloat16 if args.bf16 else torch.float16

    model_kwargs = dict(
        torch_dtype=compute_dtype,
        device_map="auto",
        trust_remote_code=True,
        attn_implementation="sdpa",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_quant_storage=compute_dtype,
        ),
    )

    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        **model_kwargs,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw_ds = load_dataset("json", data_files=args.train_jsonl)["train"]
    train_ds = raw_ds.map(
        lambda x: convert_text_record_to_messages(x["text"]),
        remove_columns=raw_ds.column_names,
        desc="Converting Qwen-style text to messages",
    )

    peft_config = LoraConfig(
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        r=args.lora_r,
        bias="none",
        target_modules="all-linear",
        task_type="CAUSAL_LM",
        modules_to_save=["lm_head", "embed_tokens"],
        use_dora=args.use_dora,
    )

    train_args = SFTConfig(
        output_dir=args.output_dir,
        max_length=args.max_length,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=2,
        bf16=args.bf16,
        fp16=not args.bf16,
        lr_scheduler_type="cosine",
        report_to="none",
        gradient_checkpointing=args.gradient_checkpointing,
        remove_unused_columns=False,
        dataset_kwargs={
            "add_special_tokens": False,
            "append_concat_token": True,
        },
        assistant_only_loss=False,
        optim="paged_adamw_8bit",
        ddp_find_unused_parameters=False,
    )

    trainer = SFTTrainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
