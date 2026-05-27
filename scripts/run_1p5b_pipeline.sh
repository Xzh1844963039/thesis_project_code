#!/usr/bin/env bash
set -e

cd /data1/xzh/gap_repro

echo "===== [1/6] run gapaware 1.5B data generation ====="
CUDA_VISIBLE_DEVICES=2 python run_gapaware.py --cfg ./configs/gapaware_qwen25_math_1p5b_learn_v3_1000.yaml

echo "===== [2/6] make SFT data ====="
python make_sft_from_gapaware_benchmark_chat.py \
  --gapaware_jsonl ./out/gapaware_math_train_qwen25_math_1p5b.learn_v3.1000.jsonl \
  --out_prefix ./out/sft_benchmark_chat_qwen25_math_1p5b_learn_v3 \
  --dev_ratio 0.1 \
  --seed 42

echo "===== [3/6] train 1.5B base ====="
CUDA_VISIBLE_DEVICES=2 python train_student_sft_lora_chat_qwen25_official.py \
  --cfg ./configs/qwen25_math_official_learn_v3.yaml \
  --model_key qwen25_math_1p5b \
  --mode base

echo "===== [4/6] train 1.5B final ====="
CUDA_VISIBLE_DEVICES=2 python train_student_sft_lora_chat_qwen25_official.py \
  --cfg ./configs/qwen25_math_official_learn_v3.yaml \
  --model_key qwen25_math_1p5b \
  --mode final

echo "===== [5/6] eval 1.5B base ====="
CUDA_VISIBLE_DEVICES=2 python eval_math_benchmark_chat_qwen25_official.py \
  --cfg ./configs/qwen25_math_official_learn_v3.yaml \
  --model_key qwen25_math_1p5b \
  --mode base

echo "===== [6/6] eval 1.5B final ====="
CUDA_VISIBLE_DEVICES=2 python eval_math_benchmark_chat_qwen25_official.py \
  --cfg ./configs/qwen25_math_official_learn_v3.yaml \
  --model_key qwen25_math_1p5b \
  --mode final

echo "===== ALL DONE ====="
