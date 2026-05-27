#!/bin/bash
set -e

cd /data1/xzh/gap_repro

CUDA_VISIBLE_DEVICES=5 python train_student_sft_lora_chat_qwen25_official.py \
  --cfg ./configs/qwen25_general_official_deepmath_v1.yaml \
  --model_key qwen25_math_1p5b \
  --mode base

CUDA_VISIBLE_DEVICES=5 python eval_math_benchmark_chat_qwen25_official.py \
  --cfg ./configs/qwen25_general_official_deepmath_v1.yaml \
  --model_key qwen25_math_1p5b \
  --mode base

CUDA_VISIBLE_DEVICES=5 python train_student_sft_lora_chat_qwen25_official.py \
  --cfg ./configs/qwen25_general_official_deepmath_v1.yaml \
  --model_key qwen25_math_1p5b \
  --mode final

CUDA_VISIBLE_DEVICES=5 python eval_math_benchmark_chat_qwen25_official.py \
  --cfg ./configs/qwen25_general_official_deepmath_v1.yaml \
  --model_key qwen25_math_1p5b \
  --mode final
