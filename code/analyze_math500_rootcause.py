import json
import re
from collections import Counter

INPUT_PATH = "/data/xzh/gap_repro/out/fixed5000_gpt4omini_qwen25_math_1p5b_srft_sft_packed_len2048_lr7e6_ep5_8gpu_eval/math500/test_qwen25-math-cot_-1_seed0_t0.6_s0_e-1.jsonl"
OUT_JSON = "/data/xzh/gap_repro/out/fixed5000_gpt4omini_qwen25_math_1p5b_srft_sft_packed_len2048_lr7e6_ep5_8gpu_eval/math500/rootcause_cases.jsonl"
OUT_MD = "/data/xzh/gap_repro/out/fixed5000_gpt4omini_qwen25_math_1p5b_srft_sft_packed_len2048_lr7e6_ep5_8gpu_eval/math500/rootcause_report.md"

NOISE_MARKERS = [
    "CartItem", "getColumnModel", ".GetById", "smarty", "```python", "```output",
    "Done", "café", "кафе", "สิ่งแวด", "أور", "#####"
]

def unwrap(x):
    while isinstance(x, list) and len(x) > 0:
        x = x[0]
    return x

def to_text(x):
    if x is None:
        return ""
    if isinstance(x, list):
        return "\n".join(str(v) for v in x)
    return str(x)

def to_bool(x):
    x = unwrap(x)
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

def normalize_math_text(s: str) -> str:
    s = s.strip()
    s = s.replace("$", "")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace(" ", "")
    s = s.replace("\n", "")
    s = s.replace("\t", "")
    s = s.replace("{ ", "{").replace(" }", "}")
    s = s.rstrip(".。")
    return s

def looks_truncated_pred(pred: str) -> bool:
    t = pred.strip()
    if not t:
        return True
    if t.count("{") != t.count("}"):
        return True
    if t.count("(") != t.count(")"):
        return True
    bad_suffixes = ["\\frac", "\\sqrt", "{", "(", ",", "-", "="]
    if any(t.endswith(x) for x in bad_suffixes):
        return True
    if len(t) <= 6:
        return True
    return False

def code_has_noise(code: str) -> bool:
    lower = code.lower()
    if any(m.lower() in lower for m in NOISE_MARKERS):
        return True
    if code.count("\\boxed") >= 8:
        return True
    if code.count("The final answer") >= 5:
        return True
    return False

def code_contains_gold(code: str, gold: str) -> bool:
    code_n = normalize_math_text(code)
    gold_n = normalize_math_text(gold)
    if not gold_n:
        return False
    if gold_n in code_n:
        return True

    # 容忍 boxed 包裹
    boxed = normalize_math_text(f"\\boxed{{{gold}}}")
    if boxed in code_n:
        return True

    # 容忍去掉最外层括号后的包含
    gold_simple = gold_n.strip("()")
    if gold_simple and gold_simple in code_n:
        return True

    return False

rows = []
with open(INPUT_PATH, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            rows.append(json.loads(line))

counter = Counter()
cases = []

for obj in rows:
    score = to_bool(obj.get("score"))
    if score is True:
        continue

    idx = obj.get("idx")
    level = obj.get("level")
    question = to_text(obj.get("question"))
    gold = to_text(obj.get("answer"))
    pred = to_text(obj.get("pred"))
    code = to_text(obj.get("code"))

    truncated = looks_truncated_pred(pred)
    contains_gold = code_contains_gold(code, gold)
    noisy = code_has_noise(code)

    tags = []
    if truncated:
        tags.append("pred_truncated")
    if contains_gold:
        tags.append("code_contains_gold")
    if noisy:
        tags.append("code_polluted")
    if not tags:
        tags.append("genuine_reasoning_or_equivalence_error")

    for t in tags:
        counter[t] += 1

    cases.append({
        "idx": idx,
        "level": level,
        "question": question,
        "gold": gold,
        "pred": pred,
        "tags": tags,
        "code_head": code[:5000],
    })

with open(OUT_JSON, "w", encoding="utf-8") as f:
    for c in cases:
        f.write(json.dumps(c, ensure_ascii=False) + "\n")

with open(OUT_MD, "w", encoding="utf-8") as f:
    f.write("# Math500 Root Cause Report\n\n")
    f.write(f"- total rows: {len(rows)}\n")
    f.write(f"- wrong rows: {len(cases)}\n\n")
    f.write("## tag counts\n\n")
    for k, v in counter.most_common():
        f.write(f"- {k}: {v}\n")

    for tag in ["pred_truncated", "code_contains_gold", "code_polluted", "genuine_reasoning_or_equivalence_error"]:
        f.write(f"\n## examples: {tag}\n\n")
        shown = 0
        for c in cases:
            if tag in c["tags"]:
                shown += 1
                f.write(f"### idx={c['idx']} level={c['level']}\n\n")
                f.write(f"**tags**: {c['tags']}\n\n")
                f.write(f"**question**:\n{c['question']}\n\n")
                f.write(f"**gold**:\n{c['gold']}\n\n")
                f.write(f"**pred**:\n{c['pred']}\n\n")
                f.write(f"**code_head**:\n{c['code_head']}\n\n")
                if shown >= 12:
                    break

print("=" * 100)
print("wrong_rows =", len(cases))
print("tag_counts =", dict(counter))
print("OUT_JSON =", OUT_JSON)
print("OUT_MD =", OUT_MD)
print("=" * 100)
