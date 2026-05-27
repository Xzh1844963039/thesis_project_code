#!/usr/bin/env bash
set -euo pipefail

cd /data1/xzh/gap_repro

python -u ./eval_gapaware_reasoning_answer_acc_qwen25_official.py \
  --cfg ./configs/qwen25_math_reasoning_eval.yaml \
  --model_key qwen25_math_1p5b \
  --reasoning_mode base \
  2>&1 | tee ./logs/reasoning_1p5b_original_base.log

python -u ./eval_gapaware_reasoning_answer_acc_qwen25_official.py \
  --cfg ./configs/qwen25_math_reasoning_eval.yaml \
  --model_key qwen25_math_1p5b \
  --reasoning_mode final \
  2>&1 | tee ./logs/reasoning_1p5b_original_final.log

python -u ./eval_gapaware_reasoning_answer_acc_qwen25_official.py \
  --cfg ./configs/qwen25_math_reasoning_eval.yaml \
  --model_key qwen25_math_7b \
  --reasoning_mode base \
  2>&1 | tee ./logs/reasoning_7b_original_base.log

python -u ./eval_gapaware_reasoning_answer_acc_qwen25_official.py \
  --cfg ./configs/qwen25_math_reasoning_eval.yaml \
  --model_key qwen25_math_7b \
  --reasoning_mode final \
  2>&1 | tee ./logs/reasoning_7b_original_final.log
