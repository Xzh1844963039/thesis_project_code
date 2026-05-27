#!/usr/bin/env bash
set -euo pipefail

source /data/xzh/miniconda3/bin/activate
conda activate /data/xzh/miniconda3/envs/rlvr_eval
cd /data/xzh/gap_repro

TRAIN_JSONL="/data/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_v10_gapaware_controller_v99_final_quality.jsonl"
DS_CFG="/data/xzh/gap_repro/ds_zero2_srft.json"
MODEL_PATH="/data/xzh/models/Qwen2.5-Math-1.5B"
GPUS="0,3,4,5,6,7"

run_one () {
  local NAME="$1"
  local LR="$2"
  local EPOCHS="$3"
  local GA="$4"
  local PORT="$5"

  local OUT_DIR="/data/xzh/gap_repro/out/${NAME}"
  local TRAIN_LOG="/data/xzh/gap_repro/out/train_${NAME}.log"
  local EVAL_DIR="/data/xzh/gap_repro/out/${NAME}_eval"
  local EVAL_LOG="/data/xzh/gap_repro/out/eval_${NAME}.log"

  echo "============================================================"
  echo "[START TRAIN] $NAME"
  echo "time: $(date)"
  echo "============================================================"

  NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 CUDA_VISIBLE_DEVICES=${GPUS} torchrun \
    --nproc_per_node=6 \
    --master_port="${PORT}" \
    train_srft_sft_packed_eos.py \
    --model_path "${MODEL_PATH}" \
    --train_jsonl "${TRAIN_JSONL}" \
    --output_dir "${OUT_DIR}" \
    --max_length 2048 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps "${GA}" \
    --learning_rate "${LR}" \
    --num_train_epochs "${EPOCHS}" \
    --warmup_ratio 0.08 \
    --lr_scheduler_type cosine \
    --save_steps 100 \
    --logging_steps 5 \
    --bf16 \
    --gradient_checkpointing \
    --deepspeed "${DS_CFG}" \
    2>&1 | tee "${TRAIN_LOG}"

  echo "============================================================"
  echo "[DONE TRAIN] $NAME"
  echo "time: $(date)"
  echo "============================================================"

  echo "============================================================"
  echo "[START EVAL] $NAME"
  echo "time: $(date)"
  echo "============================================================"

  bash run_srft_math500_base_strict.sh \
    0 \
    "${OUT_DIR}" \
    "${EVAL_DIR}" \
    2>&1 | tee "${EVAL_LOG}"

  echo "============================================================"
  echo "[DONE EVAL] $NAME"
  echo "time: $(date)"
  echo "============================================================"
}

run_one "fixed5000_v99_fullsft_len2048_lr5e6_ep8_ga12_6gpu"  "5e-6"  "8"  "12" "29651"
run_one "fixed5000_v99_fullsft_len2048_lr3e6_ep10_ga12_6gpu" "3e-6" "10" "12" "29652"
run_one "fixed5000_v99_fullsft_len2048_lr4e6_ep6_ga12_6gpu"  "4e-6"  "6"  "12" "29653"

echo "ALL JOBS FINISHED: $(date)"
