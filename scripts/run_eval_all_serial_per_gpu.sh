#!/bin/bash
set -e

cd /data1/xzh/gap_repro

CFG=./configs/qwen25_general_official_deepmath_fixcot1000_full_eval.yaml
PY=eval_math_benchmark_chat_qwen25_official_vllm.py

nohup bash -c "
CUDA_VISIBLE_DEVICES=5 python $PY \
  --cfg $CFG \
  --model_key qwen25_math_1p5b \
  --mode base && \
CUDA_VISIBLE_DEVICES=5 python $PY \
  --cfg $CFG \
  --model_key qwen25_math_1p5b \
  --mode final
" > ./out/eval_1p5b_gpu5.log 2>&1 &

PID_1=$!

nohup bash -c "
CUDA_VISIBLE_DEVICES=6 python $PY \
  --cfg $CFG \
  --model_key qwen25_math_7b \
  --mode base && \
CUDA_VISIBLE_DEVICES=6 python $PY \
  --cfg $CFG \
  --model_key qwen25_math_7b \
  --mode final
" > ./out/eval_7b_gpu6.log 2>&1 &

PID_2=$!

echo "Started:"
echo "1.5B eval serial on GPU5 pid=$PID_1 log=./out/eval_1p5b_gpu5.log"
echo "7B eval serial on GPU6   pid=$PID_2 log=./out/eval_7b_gpu6.log"
