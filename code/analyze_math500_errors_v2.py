import json
import re
from collections import Counter, defaultdict

INPUT_PATH = "/data/xzh/gap_repro/out/fixed5000_gpt4omini_qwen25_math_1p5b_srft_sft_packed_len2048_lr7e6_ep5_8gpu_eval/math500/test_qwen25-math-cot_-1_seed0_t0.6_s0_e-1.jsonl"
OUT_JSON = "/data/xzh/gap_repro/out/fixed5000_gpt4omini_qwen25_math_1p5b_srft_sft_packed_len2048_lr7e6_ep5_8gpu_eval/math500/error_cases_v2.jsonl"
OUT_MD = "/data/xzh/gap_repro/out/fixed5000_gpt4omini_qwen25_math_1p5b_srft_sft_packed_len2048_lr7e6_ep5_8gpu_eval/math500/error_report_v2.md"

def unwrap_scalar(x):
    while isinstance(x, list) and len(x) > 0:
        x = x[0]
    return x

def to_text(x):
    if x is None:
        return ""
    if isinstance(x, list):
        return "\n".join(str(v) for v in x)
    return str(x)

def normalize_bool(x):
    x = unwrap_scalar(x)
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

def classify_case(pred_text, code_text, gold_text):
    t = (pred_text or "").strip()
    c = (code_text or "").strip()
    g = (gold_text or "").strip()

    if not t:
        return "empty_pred"

    if len(t) < 4:
        return "too_short_pred"

    # 看起来像被截断，例如 \frac{\pi 没闭合
    if t.count("{") != t.count("}"):
        return "truncated_or_unbalanced_pred"

    # 明显没有收完
    if t.endswith("\\frac") or t.endswith("\\sqrt") or t.endswith("{") or t.endswith("("):
        return "truncated_or_unfinished_pred"

    # code 污染
    noisy_markers = [
        "CartItem", "getColumnModel", ".GetById", "smarty", "café",
        "кафе", "สิ่งแวด", "أور", "#####", "```python", "```output"
    ]
    if any(m.lower() in c.lower() for m in noisy_markers):
        return "generation_pollution"

    # 预测里没有完整 boxed / final pattern
    lower_t = t.lower()
    if "\\boxed" not in t and "answer" not in lower_t and "final answer" not in lower_t:
        return "no_final_pattern"

    # 预测和 gold 很像但仍错，可能是抽取/格式问题
    gold_core = re.sub(r"\s+", "", g)
    pred_core = re.sub(r"\s+", "", t)
    if gold_core and (gold_core in pred_core or pred_core in gold_core):
        return "close_but_extraction_or_format_error"

    return "reasoning_or_answer_wrong"

rows = []
with open(INPUT_PATH, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            rows.append(json.loads(line))

errors = []
reason_counter = Counter()
level_counter = Counter()
level_total = Counter()

for obj in rows:
    level = obj.get("level", "UNKNOWN")
    level_total[level] += 1

    score = normalize_bool(obj.get("score"))
    if score is True:
        continue

    pred = to_text(obj.get("pred"))
    code = to_text(obj.get("code"))
    gold = to_text(obj.get("answer"))
    question = to_text(obj.get("question"))
    idx = obj.get("idx")

    reason = classify_case(pred, code, gold)
    reason_counter[reason] += 1
    level_counter[(level, reason)] += 1

    errors.append({
        "idx": idx,
        "level": level,
        "question": question,
        "gold_answer": gold,
        "pred": pred,
        "code": code[:4000],
        "auto_reason": reason,
    })

with open(OUT_JSON, "w", encoding="utf-8") as f:
    for e in errors:
        f.write(json.dumps(e, ensure_ascii=False) + "\n")

with open(OUT_MD, "w", encoding="utf-8") as f:
    f.write("# Math500 Error Report v2\n\n")
    f.write(f"- total rows: {len(rows)}\n")
    f.write(f"- error rows exported: {len(errors)}\n\n")

    f.write("## Auto reason counts\n\n")
    for k, v in reason_counter.most_common():
        f.write(f"- {k}: {v}\n")

    f.write("\n## Error rate by level\n\n")
    for lv in sorted(level_total, key=lambda x: str(x)):
        wrong = sum(v for (l, _), v in level_counter.items() if l == lv)
        tot = level_total[lv]
        f.write(f"- level {lv}: {wrong}/{tot} = {wrong / tot * 100:.2f}%\n")

    f.write("\n## First 30 error cases\n\n")
    for i, e in enumerate(errors[:30], 1):
        f.write(f"### {i}. idx={e['idx']} level={e['level']}\n\n")
        f.write(f"**auto_reason**: {e['auto_reason']}\n\n")
        f.write(f"**question**:\n{e['question']}\n\n")
        f.write(f"**gold_answer**:\n{e['gold_answer']}\n\n")
        f.write(f"**pred**:\n{e['pred']}\n\n")
        f.write(f"**code_head**:\n{e['code']}\n\n")

print("=" * 100)
print("num_rows   =", len(rows))
print("num_errors =", len(errors))
print("reason_counts =", dict(reason_counter))
print("OUT_JSON =", OUT_JSON)
print("OUT_MD   =", OUT_MD)
print("=" * 100)
