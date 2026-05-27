#!/usr/bin/env bash
set -euo pipefail

cd /data1/xzh/gap_repro
source /data1/xzh/miniconda3/etc/profile.d/conda.sh
conda activate qwen_eval310

mkdir -p ./out/eval_logs_fixcot1000

CUDA_VISIBLE_DEVICES=5,6 python eval_math_benchmark_chat_qwen25_official_vllm.py \
  --cfg ./configs/qwen25_general_official_deepmath_fixcot1000_full_eval.yaml \
  --model_key qwen25_math_1p5b \
  --mode base \
  --tensor_parallel_size 2 \
  --max_model_len 32768 2>&1 | tee ./out/eval_logs_fixcot1000/qwen25_math_1p5b.base.log

CUDA_VISIBLE_DEVICES=5,6 python eval_math_benchmark_chat_qwen25_official_vllm.py \
  --cfg ./configs/qwen25_general_official_deepmath_fixcot1000_full_eval.yaml \
  --model_key qwen25_math_1p5b \
  --mode final \
  --tensor_parallel_size 2 \
  --max_model_len 32768 2>&1 | tee ./out/eval_logs_fixcot1000/qwen25_math_1p5b.final.log

CUDA_VISIBLE_DEVICES=5,6 python eval_math_benchmark_chat_qwen25_official_vllm.py \
  --cfg ./configs/qwen25_general_official_deepmath_fixcot1000_full_eval.yaml \
  --model_key qwen25_math_7b \
  --mode base \
  --tensor_parallel_size 2 \
  --max_model_len 32768 2>&1 | tee ./out/eval_logs_fixcot1000/qwen25_math_7b.base.log

CUDA_VISIBLE_DEVICES=5,6 python eval_math_benchmark_chat_qwen25_official_vllm.py \
  --cfg ./configs/qwen25_general_official_deepmath_fixcot1000_full_eval.yaml \
  --model_key qwen25_math_7b \
  --mode final \
  --tensor_parallel_size 2 \
  --max_model_len 32768 2>&1 | tee ./out/eval_logs_fixcot1000/qwen25_math_7b.final.log
