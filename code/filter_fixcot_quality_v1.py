#gap_repro/filter_fixcot_quality_v1.py
import argparse
import json
import os
import re
from collections import Counter
from typing import Dict, List, Tuple, Any


def load_jsonl(path: str) -> List[Dict]:
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str, rows: List[Dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def normalize_text(s: str) -> str:
    s = (s or "").replace("\r", "\n").strip()
    s = re.sub(r"\n{3,}", "\n\n", s)
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()


def extract_cot(item: Dict) -> str:
    ans = str(item.get("answer", "") or "").strip()
    if ans:
        return normalize_text(ans)

    txt = str(item.get("text", "") or "")
    marker = "<|im_start|>assistant"
    if marker in txt:
        pos = txt.find(marker)
        tail = txt[pos + len(marker):].strip()
        if tail.startswith("Answer:"):
            tail = tail[len("Answer:"):].strip()
        return normalize_text(tail)

    return ""


def split_steps(text: str) -> List[str]:
    text = normalize_text(text)
    if not text:
        return []

    lines = [x.strip() for x in text.split("\n") if x.strip()]
    if len(lines) >= 2:
        return lines

    sents = re.split(r"(?<=[\.\!\?。])\s+", text)
    sents = [x.strip() for x in sents if x.strip()]
    return sents if sents else [text]


def count_words(text: str) -> int:
    return len(re.findall(r"\S+", text or ""))


def count_math_anchors(text: str) -> int:
    if not text:
        return 0
    score = 0
    score += len(re.findall(r"\\[A-Za-z]+", text))
    score += len(re.findall(r"-?\d+(?:\.\d+)?", text))
    score += text.count("=")
    return score


def has_boxed(text: str) -> bool:
    return bool(re.search(r"\\boxed\s*\{", text or ""))


def extract_last_boxed(text: str) -> str:
    if not text:
        return ""
    ms = re.findall(r"\\boxed\s*\{([\s\S]*?)\}", text)
    return ms[-1].strip() if ms else ""


def line_repeat_ratio(text: str) -> float:
    lines = [x.strip() for x in text.split("\n") if x.strip()]
    if not lines:
        return 0.0
    cnt = Counter(lines)
    repeated = sum(v for v in cnt.values() if v >= 2)
    return repeated / max(1, len(lines))


def token_repeat_ratio(text: str) -> float:
    toks = re.findall(r"[A-Za-z0-9_\\]+", (text or "").lower())
    if not toks:
        return 0.0
    cnt = Counter(toks)
    repeated = sum(v for _, v in cnt.items() if v >= 4)
    return repeated / max(1, len(toks))


def contains_dirty_pattern(text: str) -> bool:
    t = (text or "").lower()
    bad_patterns = [
        "```",
        '"action"',
        '"new_steps"',
        '"candidates"',
        "{",
        "}",
        "i'm sorry",
        "i am sorry",
        "as an ai",
        "cannot assist",
    ]
    if any(p in t for p in bad_patterns):
        # 对 JSON 泄漏要更谨慎一点，只在非常像结构化输出时判坏
        if ('"action"' in t) or ('"new_steps"' in t) or ('"candidates"' in t) or ("```" in t):
            return True
    return False


def build_index(rows: List[Dict]) -> Dict[str, Dict]:
    out = {}
    for r in rows:
        sid = str(r.get("sample_id", "")).strip()
        if sid:
            out[sid] = r
    return out


def judge_one(fixed_item: Dict, orig_item: Dict = None) -> Tuple[bool, Dict[str, Any]]:
    fixed_cot = extract_cot(fixed_item)
    fixed_steps = split_steps(fixed_cot)

    dbg = fixed_item.get("fix_debug", {}) if isinstance(fixed_item.get("fix_debug", {}), dict) else {}

    reasons = []
    score = 100

    if not fixed_cot.strip():
        reasons.append("empty_text")
        score -= 100

    n_words = count_words(fixed_cot)
    if n_words < 20:
        reasons.append("too_short")
        score -= 35

    if len(fixed_steps) == 0:
        reasons.append("no_steps")
        score -= 60

    if line_repeat_ratio(fixed_cot) > 0.35:
        reasons.append("repeated_lines")
        score -= 30

    if token_repeat_ratio(fixed_cot) > 0.22:
        reasons.append("repeated_tokens")
        score -= 20

    if contains_dirty_pattern(fixed_cot):
        reasons.append("dirty_generation_pattern")
        score -= 50

    fallback = bool(dbg.get("fallback", False))
    reason = str(dbg.get("reason", "") or "")
    action = str(dbg.get("action", "") or "")

    if fallback and reason in {"bad_json", "all_candidates_rejected", "empty", "blank"}:
        reasons.append(f"fallback_{reason}")
        score -= 20

    if action == "keep" and fallback:
        reasons.append("no_effective_fix")
        score -= 10

    if orig_item is not None:
        orig_cot = extract_cot(orig_item)
        orig_steps = split_steps(orig_cot)

        orig_words = count_words(orig_cot)
        if orig_words > 0:
            ratio = n_words / orig_words
            if ratio > 1.25:
                reasons.append("too_much_expansion")
                score -= 25
            elif ratio < 0.55:
                reasons.append("too_much_shrink")
                score -= 20

        orig_anchor = count_math_anchors(orig_cot)
        fixed_anchor = count_math_anchors(fixed_cot)

        if orig_anchor >= 3 and fixed_anchor < max(1, int(orig_anchor * 0.5)):
            reasons.append("lost_math_anchor")
            score -= 35

        if has_boxed(orig_cot) and not has_boxed(fixed_cot):
            reasons.append("lost_boxed")
            score -= 40

        orig_box = extract_last_boxed(orig_cot)
        fixed_box = extract_last_boxed(fixed_cot)
        if orig_box and fixed_box and (orig_box != fixed_box):
            reasons.append("boxed_changed")
            score -= 25

        if len(orig_steps) > 0 and len(fixed_steps) > len(orig_steps) + 3:
            reasons.append("too_many_new_steps")
            score -= 20

    score = max(0, score)

    # 这里阈值不要太苛刻，先抓“明显较差”的
    is_good = True
    if score < 60:
        is_good = False

    # 某些硬规则直接判坏
    hard_bad = {
        "empty_text",
        "no_steps",
        "dirty_generation_pattern",
        "lost_boxed",
        "lost_math_anchor",
    }
    if any(r in hard_bad for r in reasons):
        is_good = False

    info = {
        "score": score,
        "reasons": reasons,
        "fallback": fallback,
        "action": action,
        "n_words": n_words,
        "n_steps": len(fixed_steps),
    }
    return is_good, info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fixed_jsonl",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--orig_jsonl",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--clean_jsonl",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--bad_jsonl",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--report_json",
        type=str,
        required=True,
    )
    args = parser.parse_args()

    fixed_rows = load_jsonl(args.fixed_jsonl)
    orig_rows = load_jsonl(args.orig_jsonl)

    orig_by_sid = build_index(orig_rows)
    fixed_by_sid = build_index(fixed_rows)

    clean_rows = []
    bad_rows = []

    reason_counter = Counter()

    for row in fixed_rows:
        sid = str(row.get("sample_id", "")).strip()
        orig_row = orig_by_sid.get(sid)

        is_good, info = judge_one(row, orig_row)
        row_out = dict(row)
        row_out["quality_check"] = info

        for r in info["reasons"]:
            reason_counter[r] += 1

        if is_good:
            clean_rows.append(row_out)
        else:
            bad_rows.append(row_out)

    missing_in_fixed = sorted(list(set(orig_by_sid.keys()) - set(fixed_by_sid.keys())))

    report = {
        "fixed_total": len(fixed_rows),
        "orig_total": len(orig_rows),
        "clean_total": len(clean_rows),
        "bad_total": len(bad_rows),
        "missing_in_fixed_total": len(missing_in_fixed),
        "missing_in_fixed_sample_ids_head": missing_in_fixed[:50],
        "bad_reason_counts": dict(reason_counter.most_common()),
    }

    write_jsonl(args.clean_jsonl, clean_rows)
    write_jsonl(args.bad_jsonl, bad_rows)

    with open(args.report_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Saved clean to: {args.clean_jsonl}")
    print(f"Saved bad to:   {args.bad_jsonl}")
    print(f"Saved report to:{args.report_json}")


if __name__ == "__main__":
    main()