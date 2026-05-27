#gap_repro/run_srft_math500_base_strict.sh

#!/usr/bin/env bash
set -ex

GPU_IDS=$1
MODEL_PATH=$2
OUTPUT_DIR=$3

cd /data/xzh/gap_repro/One-Shot-RLVR/Qwen2.5-Eval/evaluation

TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=${GPU_IDS} python3 -u math_eval.py \
  --model_name_or_path ${MODEL_PATH} \
  --data_name math500 \
  --output_dir ${OUTPUT_DIR} \
  --split test \
  --prompt_type qwen25-math-cot \
  --num_test_sample -1 \
  --seed 0 \
  --temperature 0.6 \
  --n_sampling 1 \
  --top_p 1 \
  --start 0 \
  --end -1 \
  --use_vllm \
  --save_outputs \
  --max_tokens_per_call 3072 \
  --overwrite