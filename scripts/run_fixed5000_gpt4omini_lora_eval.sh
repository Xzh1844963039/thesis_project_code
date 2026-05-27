#!/usr/bin/env bash
set -e

cd /data1/xzh/gap_repro

# ===== Step 1: 生成 fixed5000 的 GPT-4o-mini CoT =====
python generate_cot_from_fixed_questions_parallel.py \
  --questions_jsonl /data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_questions.jsonl \
  --output_jsonl /data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot.jsonl \
  --model gpt-4o-mini \
  --temperature 0.5 \
  --top_p 1.0 \
  --max_tokens 1500 \
  --num_workers 8

# ===== Step 2: 1.5B LoRA 训练 =====
python train_srft_sft_lora.py \
  --model_path /data1/xzh/models/Qwen2.5-Math-1.5B \
  --train_jsonl /data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot.jsonl \
  --output_dir /data1/xzh/gap_repro/out/fixed5000_gpt4omini_qwen25_math_1p5b_lora \
  --max_length 2048 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 43 \
  --learning_rate 1e-4 \
  --num_train_epochs 3 \
  --warmup_ratio 0.1 \
  --logging_steps 5 \
  --save_steps 200 \
  --bf16 \
  --gradient_checkpointing

# ===== Step 3: merge LoRA =====
python merge_lora_model.py \
  --base_model /data1/xzh/models/Qwen2.5-Math-1.5B \
  --lora_model /data1/xzh/gap_repro/out/fixed5000_gpt4omini_qwen25_math_1p5b_lora \
  --output_dir /data1/xzh/gap_repro/out/fixed5000_gpt4omini_qwen25_math_1p5b_lora_merged

# ===== Step 4: strict 评测 =====
bash run_srft_math500_base_strict.sh \
  1 \
  /data1/xzh/gap_repro/out/fixed5000_gpt4omini_qwen25_math_1p5b_lora_merged \
  /data1/xzh/gap_repro/out/fixed5000_gpt4omini_qwen25_math_1p5b_lora_merged_eval