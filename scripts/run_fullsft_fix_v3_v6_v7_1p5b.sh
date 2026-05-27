#!/usr/bin/env bash
set -euo pipefail

source /data/xzh/miniconda3/bin/activate
conda activate /data/xzh/miniconda3/envs/rlvr_eval

cd /data/xzh/gap_repro

TRAIN_GPUS="0,1,2,3,4,5"
NPROC=6

MODEL_PATH="/data/xzh/models/Qwen2.5-Math-1.5B"
TRAIN_SCRIPT="/data/xzh/gap_repro/train_srft_sft_packed_eos.py"
DS_CFG="/data/xzh/gap_repro/ds_zero2_srft.json"

# ===== 数据路径：如果你机器上是 /data1/xzh/...，把下面 3 行改成 /data1/xzh/... 即可 =====
V3_DATA="/data/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_localfix_v3.jsonl"
V6_DATA="/data/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_localfix_v6_student_qwen25_math_1p5b.jsonl"
V7_DATA="/data/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_localfix_v7_balanced_qwen25_math_1p5b_full5000_merged.jsonl"

run_one () {
  local NAME="$1"
  local DATA="$2"
  local PORT="$3"

  local OUT_DIR="/data/xzh/gap_repro/out/${NAME}_fullsft_packed_eos_len2048_lr7e6_ep6_6gpu"
  local TRAIN_LOG="/data/xzh/gap_repro/out/train_${NAME}_fullsft_packed_eos_len2048_lr7e6_ep6_6gpu.log"
  local EVAL_OUT="${OUT_DIR}_eval"
  local EVAL_LOG="/data/xzh/gap_repro/out/eval_${NAME}_fullsft_packed_eos_len2048_lr7e6_ep6_6gpu.log"

  echo "=================================================="
  echo "[START TRAIN] ${NAME}"
  echo "DATA = ${DATA}"
  echo "OUT  = ${OUT_DIR}"
  echo "=================================================="

  NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 CUDA_VISIBLE_DEVICES=${TRAIN_GPUS} torchrun \
    --nproc_per_node=${NPROC} \
    --master_port=${PORT} \
    "${TRAIN_SCRIPT}" \
    --model_path "${MODEL_PATH}" \
    --train_jsonl "${DATA}" \
    --output_dir "${OUT_DIR}" \
    --max_length 2048 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 12 \
    --learning_rate 7e-6 \
    --num_train_epochs 6 \
    --warmup_ratio 0.08 \
    --lr_scheduler_type cosine \
    --save_steps 100 \
    --logging_steps 5 \
    --bf16 \
    --gradient_checkpointing \
    --deepspeed "${DS_CFG}" \
    > "${TRAIN_LOG}" 2>&1

  echo "=================================================="
  echo "[DONE TRAIN] ${NAME}"
  echo "TRAIN LOG = ${TRAIN_LOG}"
  echo "=================================================="

  echo "=================================================="
  echo "[START EVAL] ${NAME}"
  echo "MODEL = ${OUT_DIR}"
  echo "EVAL  = ${EVAL_OUT}"
  echo "=================================================="

  bash /data/xzh/gap_repro/run_srft_math500_base_strict.sh \
    0 \
    "${OUT_DIR}" \
    "${EVAL_OUT}" \
    > "${EVAL_LOG}" 2>&1

  echo "=================================================="
  echo "[DONE EVAL] ${NAME}"
  echo "EVAL LOG = ${EVAL_LOG}"
  echo "=================================================="

  tail -n 20 "${EVAL_LOG}" || true
}

run_one "fixed5000_localfix_v3_qwen25_math_1p5b" "${V3_DATA}" 29610
run_one "fixed5000_localfix_v6_qwen25_math_1p5b" "${V6_DATA}" 29611
run_one "fixed5000_localfix_v7_qwen25_math_1p5b" "${V7_DATA}" 29612

echo "=================================================="
echo "ALL DONE"
echo "=================================================="
