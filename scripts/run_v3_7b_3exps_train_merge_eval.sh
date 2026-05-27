#gap_repro/run_v3_7b_3exps_train_merge_eval.sh
#!/usr/bin/env bash
set -euo pipefail

cd /data1/xzh/gap_repro

TRAIN_GPUS="1,2,3,4,5"
NPROC=5
EVAL_GPU="5"

BASE_MODEL="/data1/xzh/models/Qwen2.5-Math-7B"
TRAIN_JSONL="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_localfix_v3.jsonl"

TRAIN_SCRIPT="/data1/xzh/gap_repro/train_qlora_dora_completion.py"
MERGE_SCRIPT="/data1/xzh/gap_repro/merge_lora_model.py"
EVAL_SCRIPT="/data1/xzh/gap_repro/run_srft_math500_base_strict.sh"

copy_tokenizer_7b () {
  local OUTDIR="$1"
  mkdir -p "${OUTDIR}"
  cp "${BASE_MODEL}/tokenizer_config.json" "${OUTDIR}/"
  cp "${BASE_MODEL}/tokenizer.json" "${OUTDIR}/"
  cp "${BASE_MODEL}/special_tokens_map.json" "${OUTDIR}/" 2>/dev/null || true
  cp "${BASE_MODEL}/vocab.json" "${OUTDIR}/" 2>/dev/null || true
  cp "${BASE_MODEL}/merges.txt" "${OUTDIR}/" 2>/dev/null || true
}

run_one () {
  local EXP_NAME="$1"
  local LR="$2"
  local GA="$3"
  local MASTER_PORT="$4"

  local OUTDIR="/data1/xzh/gap_repro/out/${EXP_NAME}"
  local MERGED_DIR="${OUTDIR}_merged"
  local EVAL_DIR="${MERGED_DIR}_eval"

  local TRAIN_LOG="/data1/xzh/gap_repro/out/train_${EXP_NAME}.log"
  local EVAL_LOG="/data1/xzh/gap_repro/out/eval_${EXP_NAME}.log"

  echo "=================================================="
  echo "[START] ${EXP_NAME}"
  echo "LR=${LR}  GA=${GA}"
  echo "OUTDIR=${OUTDIR}"
  echo "=================================================="

  CUDA_VISIBLE_DEVICES=${TRAIN_GPUS} torchrun \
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

  CUDA_VISIBLE_DEVICES=${EVAL_GPU} python "${MERGE_SCRIPT}" \
    --base_model "${BASE_MODEL}" \
    --lora_model "${OUTDIR}" \
    --output_dir "${MERGED_DIR}"

  copy_tokenizer_7b "${MERGED_DIR}"

  echo "[EVAL] ${EXP_NAME}"

  bash "${EVAL_SCRIPT}" \
    "${EVAL_GPU}" \
    "${MERGED_DIR}" \
    "${EVAL_DIR}" \
    2>&1 | tee "${EVAL_LOG}"

  echo "[DONE] ${EXP_NAME}"
}

# --------------------------------------------------
# 1) v3-7B: lr=2e-4, ga=24
# --------------------------------------------------
run_one \
  "fixed5000_gpt4omini_localfix_v3_qwen25_math_7b_qlora_dora_len3072_retry_lr2e4_ga24" \
  "2e-4" \
  "24" \
  "29641"

# --------------------------------------------------
# 2) v3-7B: lr=1.8e-4, ga=16
# --------------------------------------------------
run_one \
  "fixed5000_gpt4omini_localfix_v3_qwen25_math_7b_qlora_dora_len3072_retry_lr18e5_ga16" \
  "1.8e-4" \
  "16" \
  "29642"

# --------------------------------------------------
# 3) v3-7B: lr=2e-4, ga=16
# --------------------------------------------------
run_one \
  "fixed5000_gpt4omini_localfix_v3_qwen25_math_7b_qlora_dora_len3072_retry_lr2e4_ga16" \
  "2e-4" \
  "16" \
  "29643"

echo "=================================================="
echo "ALL 3 EXPERIMENTS FINISHED"
echo "=================================================="