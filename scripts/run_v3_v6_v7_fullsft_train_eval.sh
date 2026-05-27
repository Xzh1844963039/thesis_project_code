#!/usr/bin/env bash
set -euo pipefail

cd /data/xzh/gap_repro

source /data/xzh/miniconda3/bin/activate
conda activate /data/xzh/miniconda3/envs/rlvr_eval

export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export TOKENIZERS_PARALLELISM=false

MODEL_PATH="/data/xzh/models/Qwen2.5-Math-1.5B"
TRAIN_SCRIPT="/data/xzh/gap_repro/train_srft_sft.py"
EVAL_SCRIPT="/data/xzh/gap_repro/run_srft_math500_base_strict.sh"

declare -A DATA_MAP
DATA_MAP["v3"]="/data/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_localfix_v3.jsonl"
DATA_MAP["v6"]="/data/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_localfix_v6_student_qwen25_math_1p5b.jsonl"
DATA_MAP["v7"]="/data/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_localfix_v7_balanced_qwen25_math_1p5b_full5000_merged.jsonl"

for TAG in v3 v6 v7; do
  TRAIN_JSONL="${DATA_MAP[$TAG]}"

  OUT_DIR="/data/xzh/gap_repro/out/fixed5000_${TAG}_qwen25_math_1p5b_srft_sft_chattemplate_masked_len2048_lr1e5_7gpu"
  TRAIN_LOG="/data/xzh/gap_repro/out/train_fixed5000_${TAG}_qwen25_math_1p5b_srft_sft_chattemplate_masked_len2048_lr1e5_7gpu.log"
  EVAL_OUT_DIR="${OUT_DIR}_eval"
  EVAL_LOG="/data/xzh/gap_repro/out/eval_fixed5000_${TAG}_qwen25_math_1p5b_srft_sft_chattemplate_masked_len2048_lr1e5_7gpu.log"

  echo "=================================================="
  echo "START TRAIN ${TAG}"
  echo "TRAIN_JSONL=${TRAIN_JSONL}"
  echo "OUT_DIR=${OUT_DIR}"
  echo "=================================================="

  CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 torchrun \
    --nproc_per_node=7 \
    --master_port=$((29590 + ${#TAG})) \
    "${TRAIN_SCRIPT}" \
    --model_path "${MODEL_PATH}" \
    --train_jsonl "${TRAIN_JSONL}" \
    --output_dir "${OUT_DIR}" \
    --max_length 2048 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 12 \
    --learning_rate 1e-5 \
    --num_train_epochs 3 \
    --warmup_ratio 0.1 \
    --save_steps 200 \
    --logging_steps 5 \
    --bf16 \
    --gradient_checkpointing \
    2>&1 | tee "${TRAIN_LOG}"

  echo "=================================================="
  echo "START EVAL ${TAG}"
  echo "MODEL=${OUT_DIR}"
  echo "EVAL_OUT_DIR=${EVAL_OUT_DIR}"
  echo "=================================================="

  bash "${EVAL_SCRIPT}" \
    1 \
    "${OUT_DIR}" \
    "${EVAL_OUT_DIR}" \
    2>&1 | tee "${EVAL_LOG}"

done

echo "=================================================="
echo "ALL DONE"
echo "=================================================="