#gap_repro/compare_fix_versions.py
import argparse
import json
import os
import random
import re
from typing import Dict, List, Tuple


def load_jsonl_by_sample_id(path: str) -> Dict[str, dict]:
    data = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            sid = str(obj.get("sample_id"))
            data[sid] = obj
    return data


def normalize_text(s: str) -> str:
    s = (s or "").replace("\r", "\n").strip()
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s


def split_steps(text: str) -> List[str]:
    text = normalize_text(text)
    if not text:
        return []

    lines = [x.strip() for x in text.split("\n") if x.strip()]
    if len(lines) >= 3:
        return lines

    parts = re.split(r"(?=(?:^|\s)(?:Step\s*\d+[:.]|\d+[.)]))", text)
    parts = [x.strip() for x in parts if x.strip()]
    if len(parts) >= 3:
        return parts

    sents = re.split(r"(?<=[\.\!\?。])\s+", text)
    sents = [x.strip() for x in sents if x.strip()]
    return sents if sents else [text]


def extract_answer(obj: dict) -> str:
    ans = str(obj.get("answer", "") or "").strip()
    if ans:
        return normalize_text(ans)

    text = str(obj.get("text", "") or "")
    marker = "<|im_start|>assistant"
    if marker in text:
        idx = text.find(marker)
        tail = text[idx + len(marker):].strip()
        if tail.startswith("Answer:"):
            tail = tail[len("Answer:"):].strip()
        return normalize_text(tail)

    return ""


def has_boxed(text: str) -> bool:
    return bool(re.search(r"\\boxed\s*\{", text or ""))


def text_stats(text: str) -> dict:
    steps = split_steps(text)
    return {
        "chars": len(text),
        "words": len(re.findall(r"\S+", text)),
        "steps": len(steps),
        "has_boxed": has_boxed(text),
    }


def short_preview(text: str, n: int = 500) -> str:
    text = normalize_text(text)
    if len(text) <= n:
        return text
    return text[:n].rstrip() + " ..."


def diff_level(a: str, b: str) -> str:
    if normalize_text(a) == normalize_text(b):
        return "same"

    la = len(a)
    lb = len(b)
    denom = max(1, la)
    ratio = abs(lb - la) / denom

    if ratio < 0.08:
        return "light"
    if ratio < 0.25:
        return "medium"
    return "heavy"


def build_rows(
    base_path: str,
    fix1_path: str,
    fix2_path: str,
) -> List[dict]:
    base = load_jsonl_by_sample_id(base_path)
    fix1 = load_jsonl_by_sample_id(fix1_path)
    fix2 = load_jsonl_by_sample_id(fix2_path)

    common_ids = sorted(set(base) & set(fix1) & set(fix2))
    rows = []

    for sid in common_ids:
        b = base[sid]
        f1 = fix1[sid]
        f2 = fix2[sid]

        b_ans = extract_answer(b)
        f1_ans = extract_answer(f1)
        f2_ans = extract_answer(f2)

        row = {
            "sample_id": sid,
            "question": str(b.get("question", "")).strip(),
            "base_answer": b_ans,
            "fix1_answer": f1_ans,
            "fix2_answer": f2_ans,
            "base_stats": text_stats(b_ans),
            "fix1_stats": text_stats(f1_ans),
            "fix2_stats": text_stats(f2_ans),
            "fix1_change": diff_level(b_ans, f1_ans),
            "fix2_change": diff_level(b_ans, f2_ans),
            "fix2_fallback": bool(f2.get("fix_fallback", False)),
            "fix2_quality_reason": f2.get("fix_quality_reason", ""),
        }
        rows.append(row)

    return rows


def summarize(rows: List[dict]) -> dict:
    out = {
        "n": len(rows),
        "fix1_same": 0,
        "fix1_light": 0,
        "fix1_medium": 0,
        "fix1_heavy": 0,
        "fix2_same": 0,
        "fix2_light": 0,
        "fix2_medium": 0,
        "fix2_heavy": 0,
        "fix2_fallback": 0,
        "base_avg_steps": 0.0,
        "fix1_avg_steps": 0.0,
        "fix2_avg_steps": 0.0,
        "base_avg_words": 0.0,
        "fix1_avg_words": 0.0,
        "fix2_avg_words": 0.0,
    }

    if not rows:
        return out

    for r in rows:
        out[f"fix1_{r['fix1_change']}"] += 1
        out[f"fix2_{r['fix2_change']}"] += 1
        if r["fix2_fallback"]:
            out["fix2_fallback"] += 1

        out["base_avg_steps"] += r["base_stats"]["steps"]
        out["fix1_avg_steps"] += r["fix1_stats"]["steps"]
        out["fix2_avg_steps"] += r["fix2_stats"]["steps"]

        out["base_avg_words"] += r["base_stats"]["words"]
        out["fix1_avg_words"] += r["fix1_stats"]["words"]
        out["fix2_avg_words"] += r["fix2_stats"]["words"]

    n = len(rows)
    for k in [
        "base_avg_steps", "fix1_avg_steps", "fix2_avg_steps",
        "base_avg_words", "fix1_avg_words", "fix2_avg_words"
    ]:
        out[k] /= n

    return out


def write_sample_report(rows: List[dict], out_path: str, sample_n: int, seed: int) -> None:
    random.seed(seed)

    # 优先抽更有分析价值的样本
    buckets = {
        "fix2_fallback": [r for r in rows if r["fix2_fallback"]],
        "fix1_heavy_fix2_same_or_light": [
            r for r in rows
            if r["fix1_change"] in ("medium", "heavy") and r["fix2_change"] in ("same", "light")
        ],
        "both_changed": [
            r for r in rows
            if r["fix1_change"] != "same" and r["fix2_change"] != "same"
        ],
    }

    picked = []
    seen = set()

    for _, bucket in buckets.items():
        random.shuffle(bucket)
        for r in bucket[: max(1, sample_n // 3)]:
            sid = r["sample_id"]
            if sid not in seen:
                picked.append(r)
                seen.add(sid)

    if len(picked) < sample_n:
        rest = [r for r in rows if r["sample_id"] not in seen]
        random.shuffle(rest)
        picked.extend(rest[: sample_n - len(picked)])

    with open(out_path, "w", encoding="utf-8") as f:
        for i, r in enumerate(picked, 1):
            f.write("=" * 100 + "\n")
            f.write(f"[Sample {i}] sample_id = {r['sample_id']}\n")
            f.write(f"fix1_change = {r['fix1_change']}, fix2_change = {r['fix2_change']}, "
                    f"fix2_fallback = {r['fix2_fallback']}, "
                    f"fix2_quality_reason = {r['fix2_quality_reason']}\n\n")

            f.write("[Question]\n")
            f.write(short_preview(r["question"], 400) + "\n\n")

            f.write("[Base stats]\n")
            f.write(json.dumps(r["base_stats"], ensure_ascii=False) + "\n")
            f.write("[Fix1 stats]\n")
            f.write(json.dumps(r["fix1_stats"], ensure_ascii=False) + "\n")
            f.write("[Fix2 stats]\n")
            f.write(json.dumps(r["fix2_stats"], ensure_ascii=False) + "\n\n")

            f.write("[Base answer]\n")
            f.write(r["base_answer"] + "\n\n")

            f.write("[Fix1 answer]\n")
            f.write(r["fix1_answer"] + "\n\n")

            f.write("[Fix2 answer]\n")
            f.write(r["fix2_answer"] + "\n\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base_jsonl",
        type=str,
        default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_final.jsonl"
    )
    parser.add_argument(
        "--fix1_jsonl",
        type=str,
        default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_fixed.jsonl"
    )
    parser.add_argument(
        "--fix2_jsonl",
        type=str,
        default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_fixed_v2.jsonl"
    )
    parser.add_argument(
        "--summary_json",
        type=str,
        default="/data1/xzh/gap_repro/out/compare_fix_versions_summary.json"
    )
    parser.add_argument(
        "--sample_report",
        type=str,
        default="/data1/xzh/gap_repro/out/compare_fix_versions_samples.txt"
    )
    parser.add_argument("--sample_n", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = build_rows(args.base_jsonl, args.fix1_jsonl, args.fix2_jsonl)
    summary = summarize(rows)

    os.makedirs(os.path.dirname(args.summary_json), exist_ok=True)

    with open(args.summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    write_sample_report(rows, args.sample_report, args.sample_n, args.seed)

    print("Saved summary to:", args.summary_json)
    print("Saved sample report to:", args.sample_report)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()