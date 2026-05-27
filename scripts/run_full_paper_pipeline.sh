#!/usr/bin/env bash
set -euo pipefail

# =========================
# Config
# =========================
PROJECT_DIR="/data1/xzh/gap_repro"
MODEL_PATH="/data1/xzh/models/Qwen1.5-1.8B-Chat"
GAPAWARE_JSONL="${PROJECT_DIR}/out/gapaware_math_train.jsonl"

OUT_DIR="${PROJECT_DIR}/out"
LOG_DIR="${OUT_DIR}/logs"
mkdir -p "${LOG_DIR}"

GPU_ID="${GPU_ID:-0}"

# train config
EPOCHS=1
LR=5e-5
BATCH_SIZE=1
GRAD_ACCUM=8
MAX_INPUT_LEN=768
LORA_R=8
LORA_ALPHA=16

BASE_SFT_PREFIX="${OUT_DIR}/sft_chat_3000"
BASE_LORA_DIR="${OUT_DIR}/qwen_lora_chat_base_3000"
FINAL_LORA_DIR="${OUT_DIR}/qwen_lora_chat_final_3000"

TS=$(date +"%Y%m%d_%H%M%S")
MASTER_LOG="${LOG_DIR}/pipeline_${TS}.log"

exec > >(tee -a "${MASTER_LOG}") 2>&1

echo "=============================="
echo "[START] $(date)"
echo "PROJECT_DIR=${PROJECT_DIR}"
echo "MODEL_PATH=${MODEL_PATH}"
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

echo
echo "[2/6] Build chat SFT data from gapaware jsonl..."
python make_sft_from_gapaware_chat.py \
  --gapaware_jsonl "${GAPAWARE_JSONL}" \
  --out_prefix "${BASE_SFT_PREFIX}" \
  --dev_ratio 0.1 \
  --seed 42

echo
echo "[2.1] Check generated files..."
ls -lh "${OUT_DIR}"/sft_chat_3000.*

echo
echo "[3/6] Train LoRA with BASE CoT..."
CUDA_VISIBLE_DEVICES=${GPU_ID} python train_student_sft_lora_chat.py \
  --model_path "${MODEL_PATH}" \
  --train_jsonl "${OUT_DIR}/sft_chat_3000.base.train.jsonl" \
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
echo "[3.1] Check BASE LoRA output..."
ls -lh "${BASE_LORA_DIR}"

echo
echo "[4/6] Train LoRA with FINAL CoT..."
CUDA_VISIBLE_DEVICES=${GPU_ID} python train_student_sft_lora_chat.py \
  --model_path "${MODEL_PATH}" \
  --train_jsonl "${OUT_DIR}/sft_chat_3000.final.train.jsonl" \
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
echo "[4.1] Check FINAL LoRA output..."
ls -lh "${FINAL_LORA_DIR}"

echo
echo "[5/6] Evaluate BASE student (no finetune)..."
CUDA_VISIBLE_DEVICES=${GPU_ID} python eval_gapaware_reasoning_answer_acc.py \
  --gapaware_jsonl "${GAPAWARE_JSONL}" \
  --model_path "${MODEL_PATH}" \
  --mode both \
  --max_samples 500 \
  --max_new_tokens 16 \
  --debug_n 0 | tee "${LOG_DIR}/eval_base_student_${TS}.log"

echo
echo "[5.1] Evaluate LoRA-base-3000..."
CUDA_VISIBLE_DEVICES=${GPU_ID} python eval_gapaware_reasoning_answer_acc.py \
  --gapaware_jsonl "${GAPAWARE_JSONL}" \
  --base_model_path "${MODEL_PATH}" \
  --lora_dir "${BASE_LORA_DIR}" \
  --mode both \
  --max_samples 500 \
  --max_new_tokens 16 \
  --debug_n 0 | tee "${LOG_DIR}/eval_lora_base_3000_${TS}.log"

echo
echo "[5.2] Evaluate LoRA-final-3000..."
CUDA_VISIBLE_DEVICES=${GPU_ID} python eval_gapaware_reasoning_answer_acc.py \
  --gapaware_jsonl "${GAPAWARE_JSONL}" \
  --base_model_path "${MODEL_PATH}" \
  --lora_dir "${FINAL_LORA_DIR}" \
  --mode both \
  --max_samples 500 \
  --max_new_tokens 16 \
  --debug_n 0 | tee "${LOG_DIR}/eval_lora_final_3000_${TS}.log"

echo
echo "[6/6] Summary hints"
echo "Master log: ${MASTER_LOG}"
echo "Eval logs:"
ls -lh "${LOG_DIR}"/eval_*_${TS}.log

echo
echo "[DONE] $(date)"
