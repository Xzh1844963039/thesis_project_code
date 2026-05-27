#gap_repro/run_overnight_6_exps_20260413.sh
#!/usr/bin/env bash

set -euo pipefail

cd /data1/xzh/gap_repro

GPUS="2,3,4,5"
NPROC=4

TRAIN_SCRIPT="/data1/xzh/gap_repro/train_qlora_dora_completion.py"
MERGE_SCRIPT="/data1/xzh/gap_repro/merge_lora_model.py"
EVAL_SCRIPT="/data1/xzh/gap_repro/run_srft_math500_base_strict.sh"

MODEL_1P5B="/data1/xzh/models/Qwen2.5-Math-1.5B"
MODEL_7B="/data1/xzh/models/Qwen2.5-Math-7B"

DATA_V6_1P5B="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_localfix_v6_student_qwen25_math_1p5b.jsonl"
DATA_V7_1P5B="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_localfix_v7_balanced_qwen25_math_1p5b_full5000_merged.jsonl"
DATA_V7_7B="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_localfix_v7_balanced_qwen25_math_7b_full5000_merged.jsonl"

copy_tokenizer_1p5b () {
  local OUTDIR="$1"
  mkdir -p "${OUTDIR}"
  cp "${MODEL_1P5B}/tokenizer_config.json" "${OUTDIR}/"
  cp "${MODEL_1P5B}/tokenizer.json" "${OUTDIR}/"
  cp "${MODEL_1P5B}/special_tokens_map.json" "${OUTDIR}/" 2>/dev/null || true
  cp "${MODEL_1P5B}/vocab.json" "${OUTDIR}/" 2>/dev/null || true
  cp "${MODEL_1P5B}/merges.txt" "${OUTDIR}/" 2>/dev/null || true
}

copy_tokenizer_7b () {
  local OUTDIR="$1"
  mkdir -p "${OUTDIR}"
  cp "${MODEL_7B}/tokenizer_config.json" "${OUTDIR}/"
  cp "${MODEL_7B}/tokenizer.json" "${OUTDIR}/"
  cp "${MODEL_7B}/special_tokens_map.json" "${OUTDIR}/" 2>/dev/null || true
  cp "${MODEL_7B}/vocab.json" "${OUTDIR}/" 2>/dev/null || true
  cp "${MODEL_7B}/merges.txt" "${OUTDIR}/" 2>/dev/null || true
}

run_train_merge_eval () {
  local EXP_NAME="$1"
  local BASE_MODEL="$2"
  local TRAIN_JSONL="$3"
  local LR="$4"
  local GA="$5"
  local MASTER_PORT="$6"

  local OUTDIR="/data1/xzh/gap_repro/out/${EXP_NAME}"
  local MERGED_DIR="${OUTDIR}_merged"
  local EVAL_DIR="${MERGED_DIR}_eval"
  local TRAIN_LOG="/data1/xzh/gap_repro/out/train_${EXP_NAME}.log"
  local EVAL_LOG="/data1/xzh/gap_repro/out/eval_${EXP_NAME}.log"

  echo "=================================================="
  echo "[START] ${EXP_NAME}"
  echo "BASE_MODEL=${BASE_MODEL}"
  echo "TRAIN_JSONL=${TRAIN_JSONL}"
  echo "LR=${LR}  GA=${GA}"
  echo "OUTDIR=${OUTDIR}"
  echo "=================================================="

  CUDA_VISIBLE_DEVICES=${GPUS} torchrun \
    --nproc_per_node=${NPROC} \
    --master_port=${MASTER_PORT} \
    "${TRAIN_SCRIPT}" \
    --model_path "${BASE_MODEL}" \
    --train_jsonl "${TRAIN_JSONL}" \
    --output_dir "${OUTDIR}" \
    --max_length 3072 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps "${GA}" \
    --learning_rate "${LR}" \
    --num_train_epochs 3 \
    --warmup_ratio 0.03 \
    --logging_steps 5 \
    --save_steps 200 \
    --bf16 \
    --gradient_checkpointing \
    --use_dora \
    2>&1 | tee "${TRAIN_LOG}"

  echo "[MERGE] ${EXP_NAME}"

  CUDA_VISIBLE_DEVICES=2 python "${MERGE_SCRIPT}" \
    --base_model "${BASE_MODEL}" \
    --lora_model "${OUTDIR}" \
    --output_dir "${MERGED_DIR}"

  if [[ "${BASE_MODEL}" == "${MODEL_1P5B}" ]]; then
    copy_tokenizer_1p5b "${MERGED_DIR}"
  else
    copy_tokenizer_7b "${MERGED_DIR}"
  fi

  echo "[EVAL] ${EXP_NAME}"

  bash "${EVAL_SCRIPT}" \
    "${GPUS}" \
    "${MERGED_DIR}" \
    "${EVAL_DIR}" \
    2>&1 | tee "${EVAL_LOG}"

  echo "[DONE] ${EXP_NAME}"
}

# --------------------------------------------------
# 1) v7-7B: ga=16, lr=1.8e-4
# --------------------------------------------------
run_train_merge_eval \
  "fixed5000_localfix_v7_balanced_qwen25_math_7b_qlora_dora_len3072_retry_lr18e5_ga16" \
  "${MODEL_7B}" \
  "${DATA_V7_7B}" \
  "1.8e-4" \
  "16" \
  "29601"

# --------------------------------------------------
# 2) v7-7B: ga=12, lr=2e-4
# --------------------------------------------------
run_train_merge_eval \
  "fixed5000_localfix_v7_balanced_qwen25_math_7b_qlora_dora_len3072_retry_lr2e4_ga12" \
  "${MODEL_7B}" \
  "${DATA_V7_7B}" \
  "2e-4" \
  "12" \
  "29602"

# --------------------------------------------------
# 3) v6-1.5B: ga=8, lr=8e-5
# --------------------------------------------------
run_train_merge_eval \
  "fixed5000_localfix_v6_student_qwen25_math_1p5b_qlora_dora_len3072_retry_lr8e5_ga8" \
  "${MODEL_1P5B}" \
  "${DATA_V6_1P5B}" \
  "8e-5" \
  "8" \
  "29603"

# --------------------------------------------------
# 4) v6-1.5B: ga=12, lr=7e-5
# --------------------------------------------------
run_train_merge_eval \
  "fixed5000_localfix_v6_student_qwen25_math_1p5b_qlora_dora_len3072_retry_lr7e5_ga12" \
  "${MODEL_1P5B}" \
  "${DATA_V6_1P5B}" \
  "7e-5" \
  "12" \
  "29604"

# --------------------------------------------------
# 5) v7-1.5B: ga=8, lr=9e-5
# --------------------------------------------------
run_train_merge_eval \
  "fixed5000_localfix_v7_balanced_qwen25_math_1p5b_qlora_dora_len3072_retry_lr9e5_ga8" \
  "${MODEL_1P5B}" \
  "${DATA_V7_1P5B}" \
  "9e-5" \
  "8" \
  "29605"

# --------------------------------------------------
# 6) v7-1.5B: ga=12, lr=1e-4
# --------------------------------------------------
run_train_merge_eval \
  "fixed5000_localfix_v7_balanced_qwen25_math_1p5b_qlora_dora_len3072_retry_lr1e4_ga12" \
  "${MODEL_1P5B}" \
  "${DATA_V7_1P5B}" \
  "1e-4" \
  "12" \
  "29606"

echo "=================================================="
echo "ALL 6 EXPERIMENTS FINISHED"
echo "=================================================="