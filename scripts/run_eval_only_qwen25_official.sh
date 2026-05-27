#!/usr/bin/env bash
set -euo pipefail

cd /data1/xzh/gap_repro
mkdir -p logs
export CUDA_VISIBLE_DEVICES=2

# benchmark：原始模型
python -u eval_math_benchmark_chat_qwen25_official.py \
  --cfg ./configs/qwen25_math_official.yaml \
  --model_path /data1/xzh/models/Qwen2.5-Math-1.5B-Instruct \
  2>&1 | tee logs/06_eval_benchmark_qwen25_math_1p5b_original.log

python -u eval_math_benchmark_chat_qwen25_official.py \
  --cfg ./configs/qwen25_math_official.yaml \
  --model_path /data1/xzh/models/Qwen2.5-Math-7B-Instruct \
  2>&1 | tee logs/07_eval_benchmark_qwen25_math_7b_original.log

# benchmark：base / final 微调模型
python -u eval_math_benchmark_chat_qwen25_official.py \
  --cfg ./configs/qwen25_math_official.yaml \
  --model_key qwen25_math_1p5b \
  --mode base \
  2>&1 | tee logs/08_eval_benchmark_qwen25_math_1p5b_base.log

python -u eval_math_benchmark_chat_qwen25_official.py \
  --cfg ./configs/qwen25_math_official.yaml \
  --model_key qwen25_math_1p5b \
  --mode final \
  2>&1 | tee logs/09_eval_benchmark_qwen25_math_1p5b_final.log

python -u eval_math_benchmark_chat_qwen25_official.py \
  --cfg ./configs/qwen25_math_official.yaml \
  --model_key qwen25_math_7b \
  --mode base \
  2>&1 | tee logs/10_eval_benchmark_qwen25_math_7b_base.log

python -u eval_math_benchmark_chat_qwen25_official.py \
  --cfg ./configs/qwen25_math_official.yaml \
  --model_key qwen25_math_7b \
  --mode final \
  2>&1 | tee logs/11_eval_benchmark_qwen25_math_7b_final.log

# reasoning-conditioned：原始模型
python -u eval_gapaware_reasoning_answer_acc_qwen25_official.py \
  --cfg ./configs/qwen25_math_official.yaml \
  --model_key qwen25_math_1p5b \
  --reasoning_mode base \
  2>&1 | tee logs/12_eval_reasoning_qwen25_math_1p5b_original_base.log

python -u eval_gapaware_reasoning_answer_acc_qwen25_official.py \
  --cfg ./configs/qwen25_math_official.yaml \
  --model_key qwen25_math_1p5b \
  --reasoning_mode final \
  2>&1 | tee logs/13_eval_reasoning_qwen25_math_1p5b_original_final.log

python -u eval_gapaware_reasoning_answer_acc_qwen25_official.py \
  --cfg ./configs/qwen25_math_official.yaml \
  --model_key qwen25_math_7b \
  --reasoning_mode base \
  2>&1 | tee logs/14_eval_reasoning_qwen25_math_7b_original_base.log

python -u eval_gapaware_reasoning_answer_acc_qwen25_official.py \
  --cfg ./configs/qwen25_math_official.yaml \
  --model_key qwen25_math_7b \
  --reasoning_mode final \
  2>&1 | tee logs/15_eval_reasoning_qwen25_math_7b_original_final.log

# reasoning-conditioned：base 微调模型
python -u eval_gapaware_reasoning_answer_acc_qwen25_official.py \
  --cfg ./configs/qwen25_math_official.yaml \
  --model_key qwen25_math_1p5b \
  --train_mode base \
  --reasoning_mode base \
  2>&1 | tee logs/16_eval_reasoning_qwen25_math_1p5b_base_base.log

python -u eval_gapaware_reasoning_answer_acc_qwen25_official.py \
  --cfg ./configs/qwen25_math_official.yaml \
  --model_key qwen25_math_1p5b \
  --train_mode base \
  --reasoning_mode final \
  2>&1 | tee logs/17_eval_reasoning_qwen25_math_1p5b_base_final.log

python -u eval_gapaware_reasoning_answer_acc_qwen25_official.py \
  --cfg ./configs/qwen25_math_official.yaml \
  --model_key qwen25_math_7b \
  --train_mode base \
  --reasoning_mode base \
  2>&1 | tee logs/18_eval_reasoning_qwen25_math_7b_base_base.log

python -u eval_gapaware_reasoning_answer_acc_qwen25_official.py \
  --cfg ./configs/qwen25_math_official.yaml \
  --model_key qwen25_math_7b \
  --train_mode base \
  --reasoning_mode final \
  2>&1 | tee logs/19_eval_reasoning_qwen25_math_7b_base_final.log

# reasoning-conditioned：final 微调模型
python -u eval_gapaware_reasoning_answer_acc_qwen25_official.py \
  --cfg ./configs/qwen25_math_official.yaml \
  --model_key qwen25_math_1p5b \
  --train_mode final \
  --reasoning_mode base \
  2>&1 | tee logs/20_eval_reasoning_qwen25_math_1p5b_final_base.log

python -u eval_gapaware_reasoning_answer_acc_qwen25_official.py \
  --cfg ./configs/qwen25_math_official.yaml \
  --model_key qwen25_math_1p5b \
  --train_mode final \
  --reasoning_mode final \
  2>&1 | tee logs/21_eval_reasoning_qwen25_math_1p5b_final_final.log

python -u eval_gapaware_reasoning_answer_acc_qwen25_official.py \
  --cfg ./configs/qwen25_math_official.yaml \
  --model_key qwen25_math_7b \
  --train_mode final \
  --reasoning_mode base \
  2>&1 | tee logs/22_eval_reasoning_qwen25_math_7b_final_base.log

python -u eval_gapaware_reasoning_answer_acc_qwen25_official.py \
  --cfg ./configs/qwen25_math_official.yaml \
  --model_key qwen25_math_7b \
  --train_mode final \
  --reasoning_mode final \
  2>&1 | tee logs/23_eval_reasoning_qwen25_math_7b_final_final.log
