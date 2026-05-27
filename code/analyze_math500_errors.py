import json
import re
from collections import Counter

INPUT_PATH = "/data/xzh/gap_repro/out/fixed5000_gpt4omini_qwen25_math_1p5b_srft_sft_packed_len2048_lr7e6_ep5_8gpu_eval/math500/test_qwen25-math-cot_-1_seed0_t0.6_s0_e-1.jsonl"
OUT_JSON = "/data/xzh/gap_repro/out/fixed5000_gpt4omini_qwen25_math_1p5b_srft_sft_packed_len2048_lr7e6_ep5_8gpu_eval/math500/error_cases.jsonl"
OUT_MD = "/data/xzh/gap_repro/out/fixed5000_gpt4omini_qwen25_math_1p5b_srft_sft_packed_len2048_lr7e6_ep5_8gpu_eval/math500/error_report.md"

PRED_CANDIDATES = ["pred", "prediction", "model_output", "completion", "response", "output", "generated_text", "code"]
CORRECT_CANDIDATES = ["correct", "is_correct", "score", "judgement", "judge", "match", "equiv"]
GOLD_CANDIDATES = ["answer", "gt", "gold", "gold_answer"]
QUESTION_CANDIDATES = ["problem", "question", "prompt"]
ID_CANDIDATES = ["unique_id", "idx", "id"]

def pick_key(obj, candidates):
    for k in candidates:
        if k in obj:
            return k
    return None

def get_pred_text(obj, pred_key):
    if pred_key is None:
        return ""
    val = obj.get(pred_key, "")
    if isinstance(val, list):
        return "\n".join(str(x) for x in val)
    return str(val)

def normalize_bool(x):
    if isinstance(x, bool):
        return x
    if isinstance(x, (int, float)):
        return bool(x)
    s = str(x).strip().lower()
    if s in {"true", "1", "yes", "correct"}:
        return True
    if s in {"false", "0", "no", "wrong", "incorrect"}:
        return False
    return None

def classify_case(pred_text, obj):
    t = pred_text.strip()
    if not t:
        return "empty_output"

    if len(t) < 5:
        return "too_short"

    lower = t.lower()

    if "boxed" not in lower and "\\boxed" not in t:
        if "answer:" not in lower and "final answer" not in lower:
            return "no_final_answer_pattern"

    if re.search(r"i cannot|sorry|cannot solve|can't solve", lower):
        return "refusal_or_abort"

    if len(t) > 4000:
        return "too_long_output"

    return "reasoning_or_answer_wrong"

rows = []
with open(INPUT_PATH, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            rows.append(json.loads(line))

if not rows:
    raise ValueError("No rows found.")

sample = rows[0]
pred_key = pick_key(sample, PRED_CANDIDATES)
correct_key = pick_key(sample, CORRECT_CANDIDATES)
gold_key = pick_key(sample, GOLD_CANDIDATES)
question_key = pick_key(sample, QUESTION_CANDIDATES)
id_key = pick_key(sample, ID_CANDIDATES)

errors = []
counter = Counter()

for obj in rows:
    correct = None
    if correct_key is not None:
        correct = normalize_bool(obj.get(correct_key))

    # 如果没有明确 correct 字段，就尽量根据 score 猜
    if correct is None and correct_key is not None:
        v = obj.get(correct_key)
        if isinstance(v, (int, float)):
            correct = bool(v)

    # 没有 correct 字段时无法可靠判断，先跳过
    if correct is None:
        continue

    if correct:
        continue

    pred_text = get_pred_text(obj, pred_key)
    reason = classify_case(pred_text, obj)
    counter[reason] += 1

    errors.append({
        "id": obj.get(id_key),
        "question": obj.get(question_key),
        "gold_answer": obj.get(gold_key),
        "prediction": pred_text,
        "auto_reason": reason,
        "raw": obj,
    })

with open(OUT_JSON, "w", encoding="utf-8") as f:
    for x in errors:
        f.write(json.dumps(x, ensure_ascii=False) + "\n")

with open(OUT_MD, "w", encoding="utf-8") as f:
    f.write("# Math500 Error Report\n\n")
    f.write(f"- total rows: {len(rows)}\n")
    f.write(f"- error rows exported: {len(errors)}\n\n")
    f.write("## Auto reason counts\n\n")
    for k, v in counter.most_common():
        f.write(f"- {k}: {v}\n")

    f.write("\n## First 30 error cases\n\n")
    for i, x in enumerate(errors[:30], 1):
        f.write(f"### {i}. {x['id']}\n\n")
        f.write(f"**auto_reason**: {x['auto_reason']}\n\n")
        f.write(f"**question**:\n{x['question']}\n\n")
        f.write(f"**gold_answer**:\n{x['gold_answer']}\n\n")
        pred = x['prediction'] if x['prediction'] else "<EMPTY>"
        if len(pred) > 3000:
            pred = pred[:3000] + "\n...[truncated]..."
        f.write(f"**prediction**:\n{pred}\n\n")

print("=" * 100)
print("pred_key   =", pred_key)
print("correct_key=", correct_key)
print("gold_key   =", gold_key)
print("question_key=", question_key)
print("id_key     =", id_key)
print("num_errors =", len(errors))
print("reason_counts =", dict(counter))
print("OUT_JSON =", OUT_JSON)
print("OUT_MD   =", OUT_MD)
print("=" * 100)
