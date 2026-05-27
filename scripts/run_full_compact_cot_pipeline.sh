#!/usr/bin/env bash
set -euo pipefail

# =========================
# Compact CoT main pipeline
# For SMALL model: Qwen1.5-1.8B
# =========================
PROJECT_DIR="/data1/xzh/gap_repro"
MODEL_PATH="/data1/xzh/models/Qwen1.5-1.8B-Chat"
GAPAWARE_JSONL="${PROJECT_DIR}/out/gapaware_math_train.jsonl"
DATA_ROOT="/data1/xzh/datasets/hendrycks_math_parquet"

OUT_DIR="${PROJECT_DIR}/out"
LOG_DIR="${OUT_DIR}/logs"
mkdir -p "${LOG_DIR}"

GPU_ID="${GPU_ID:-2}"

# ===== train config for 1.8B =====
EPOCHS=1
LR=5e-5
BATCH_SIZE=1
GRAD_ACCUM=8
MAX_INPUT_LEN=768
LORA_R=8
LORA_ALPHA=16

# ===== compact cot config for 1.8B =====
MAX_STEPS=3
MAX_CHARS_PER_STEP=180

SFT_PREFIX="${OUT_DIR}/sft_compact_cot_3000"
BASE_LORA_DIR="${OUT_DIR}/qwen_lora_compact_base_3000"
FINAL_LORA_DIR="${OUT_DIR}/qwen_lora_compact_final_3000"

# ===== benchmark eval config for 1.8B =====
EVAL_SPLIT="test"
EVAL_SAMPLES=500
EVAL_MAX_NEW_TOKENS=96

TS=$(date +"%Y%m%d_%H%M%S")
MASTER_LOG="${LOG_DIR}/compact_cot_pipeline_${TS}.log"

exec > >(tee -a "${MASTER_LOG}") 2>&1

echo "=============================="
echo "[START] $(date)"
echo "PROJECT_DIR=${PROJECT_DIR}"
echo "MODEL_PATH=${MODEL_PATH}"
echo "DATA_ROOT=${DATA_ROOT}"
echo "GPU_ID=${GPU_ID}"
echo "MASTER_LOG=${MASTER_LOG}"
echo "=============================="

cd "${PROJECT_DIR}"

echo
echo "[1/6] Basic checks..."
python --version
which python
nvidia-smi || true

if [[ ! -f "${GAPAWARE_JSONL}" ]]; then
  echo "ERROR: gapaware jsonl not found: ${GAPAWARE_JSONL}"
  exit 1
fi

if [[ ! -d "${MODEL_PATH}" ]]; then
  echo "ERROR: model path not found: ${MODEL_PATH}"
  exit 1
fi

if [[ ! -d "${DATA_ROOT}" ]]; then
  echo "ERROR: dataset root not found: ${DATA_ROOT}"
  exit 1
fi

echo
echo "[2/6] Build compact CoT SFT data for 1.8B..."
python make_sft_from_gapaware_compact_cot.py \
  --gapaware_jsonl "${GAPAWARE_JSONL}" \
  --out_prefix "${SFT_PREFIX}" \
  --dev_ratio 0.1 \
  --seed 42 \
  --max_steps ${MAX_STEPS} \
  --max_chars_per_step ${MAX_CHARS_PER_STEP}

echo
echo "[2.1] Check generated files..."
ls -lh "${OUT_DIR}"/sft_compact_cot_3000.*

echo
echo "[3/6] Train LoRA with BASE compact CoT (for 1.8B)..."
CUDA_VISIBLE_DEVICES=${GPU_ID} python train_student_sft_lora_chat.py \
  --model_path "${MODEL_PATH}" \
  --train_jsonl "${OUT_DIR}/sft_compact_cot_3000.base.train.jsonl" \
  --out_dir "${BASE_LORA_DIR}" \
  --epochs ${EPOCHS} \
  --lr ${LR} \
  --batch_size ${BATCH_SIZE} \
  --grad_accum ${GRAD_ACCUM} \
  --max_input_len ${MAX_INPUT_LEN} \
  --lora_r ${LORA_R} \
  --lora_alpha ${LORA_ALPHA} \
  --fp16

echo
echo "[3.1] Check BASE compact CoT LoRA output..."
ls -lh "${BASE_LORA_DIR}"

echo
echo "[4/6] Train LoRA with FINAL compact CoT (for 1.8B)..."
CUDA_VISIBLE_DEVICES=${GPU_ID} python train_student_sft_lora_chat.py \
  --model_path "${MODEL_PATH}" \
  --train_jsonl "${OUT_DIR}/sft_compact_cot_3000.final.train.jsonl" \
  --out_dir "${FINAL_LORA_DIR}" \
  --epochs ${EPOCHS} \
  --lr ${LR} \
  --batch_size ${BATCH_SIZE} \
  --grad_accum ${GRAD_ACCUM} \
  --max_input_len ${MAX_INPUT_LEN} \
  --lora_r ${LORA_R} \
  --lora_alpha ${LORA_ALPHA} \
  --fp16

echo
echo "[4.1] Check FINAL compact CoT LoRA output..."
ls -lh "${FINAL_LORA_DIR}"

echo
echo "[5/6] Evaluate BASE student on benchmark (question only, compact CoT generation)..."
CUDA_VISIBLE_DEVICES=${GPU_ID} python eval_math_compact_cot_answer_acc.py \
  --model_path "${MODEL_PATH}" \
  --data_root "${DATA_ROOT}" \
  --split "${EVAL_SPLIT}" \
  --max_samples ${EVAL_SAMPLES} \
  --debug_n 0 \
  --max_new_tokens ${EVAL_MAX_NEW_TOKENS} | tee "${LOG_DIR}/compact_eval_base_student_${TS}.log"

echo
echo "[5.1] Evaluate LoRA-base-3000 on benchmark..."
CUDA_VISIBLE_DEVICES=${GPU_ID} python eval_math_compact_cot_answer_acc.py \
  --base_model_path "${MODEL_PATH}" \
  --lora_dir "${BASE_LORA_DIR}" \
  --data_root "${DATA_ROOT}" \
  --split "${EVAL_SPLIT}" \
  --max_samples ${EVAL_SAMPLES} \
  --debug_n 0 \
  --max_new_tokens ${EVAL_MAX_NEW_TOKENS} | tee "${LOG_DIR}/compact_eval_lora_base_3000_${TS}.log"

echo
echo "[5.2] Evaluate LoRA-final-3000 on benchmark..."
CUDA_VISIBLE_DEVICES=${GPU_ID} python eval_math_compact_cot_answer_acc.py \
  --base_model_path "${MODEL_PATH}" \
  --lora_dir "${FINAL_LORA_DIR}" \
  --data_root "${DATA_ROOT}" \
  --split "${EVAL_SPLIT}" \
  --max_samples ${EVAL_SAMPLES} \
  --debug_n 0 \
  --max_new_tokens ${EVAL_MAX_NEW_TOKENS} | tee "${LOG_DIR}/compact_eval_lora_final_3000_${TS}.log"

echo
echo "[6/6] Summary hints"
echo "Master log: ${MASTER_LOG}"
echo "Eval logs:"
ls -lh "${LOG_DIR}"/compact_eval_*_${TS}.log

echo
echo "[DONE] $(date)"
