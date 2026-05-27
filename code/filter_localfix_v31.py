import argparse
import json
import os
import re
from collections import Counter
from typing import Dict, List


BAD_PATTERNS = [
    "i'm sorry",
    "i am sorry",
    "cannot help",
    "can't help",
    "as an ai",
    "cannot provide",
    "not able to",
    "i cannot",
    "i can't",
]

FINAL_SIGNAL_PATTERNS = [
    r"\\boxed\s*\{",
    r"\banswer\s*[:：]",
    r"\bthe answer is\b",
    r"\btherefore\b",
    r"\bthus\b",
    r"\bhence\b",
]

STEP_LIKE_PATTERNS = [
    r"\n",
    r"\bfirst\b",
    r"\bnext\b",
    r"\bthen\b",
    r"=",
    r"\\frac",
    r"\\boxed",
    r"\d",
]


def load_jsonl(path: str) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    continue
    return rows


def write_jsonl(path: str, rows: List[Dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def extract_answer_text(item: Dict) -> str:
    ans = str(item.get("answer", "") or "").strip()
    if ans:
        return ans

    text = str(item.get("text", "") or "").strip()
    if text:
        m = re.search(r"<\|im_start\|>assistant\s*\n?(.*)$", text, flags=re.S)
        if m:
            t = m.group(1).strip()
            t = re.sub(r"^Answer:\s*", "", t)
            return t

    assistant = str(item.get("assistant", "") or "").strip()
    if assistant:
        return assistant

    msgs = item.get("messages", None)
    if isinstance(msgs, list):
        for m in reversed(msgs):
            if isinstance(m, dict) and str(m.get("role", "")).lower() == "assistant":
                content = str(m.get("content", "") or "").strip()
                if content:
                    return content
    return ""


def has_final_signal(text: str) -> bool:
    t = text or ""
    return any(re.search(p, t, flags=re.I) for p in FINAL_SIGNAL_PATTERNS)


def looks_step_like(text: str) -> bool:
    t = text or ""
    hit = 0
    for p in STEP_LIKE_PATTERNS:
        if re.search(p, t, flags=re.I):
            hit += 1
    return hit >= 2


def is_bad_text(text: str) -> bool:
    low = (text or "").lower()
    return any(p in low for p in BAD_PATTERNS)


def valid_messages_structure(item: Dict) -> bool:
    text = item.get("text", None)
    if text is not None:
        t = str(text)
        return (
            "<|im_start|>system" in t
            and "<|im_start|>user" in t
            and "<|im_start|>assistant" in t
        )

    msgs = item.get("messages", None)
    if msgs is None:
        return True
    if not isinstance(msgs, list) or len(msgs) < 2:
        return False
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_jsonl",
        type=str,
        default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_localfix_v31_raw.jsonl",
    )
    parser.add_argument(
        "--output_jsonl",
        type=str,
        default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_localfix_v31.jsonl",
    )
    parser.add_argument("--min_answer_words", type=int, default=20)
    parser.add_argument("--max_answer_words", type=int, default=900)
    args = parser.parse_args()

    rows = load_jsonl(args.input_jsonl)
    print(f"input_total = {len(rows)}")

    kept = []
    removed = Counter()
    seen_ids = set()

    for item in rows:
        sid = str(item.get("sample_id", "")).strip()
        ans = extract_answer_text(item)

        if not sid:
            removed["empty_sample_id"] += 1
            continue

        if sid in seen_ids:
            removed["duplicate_sample_id"] += 1
            continue

        if not valid_messages_structure(item):
            removed["bad_messages_structure"] += 1
            continue

        if not ans.strip():
            removed["empty_answer"] += 1
            continue

        n_words = len(re.findall(r"\S+", ans))
        if n_words < args.min_answer_words:
            removed["answer_too_short"] += 1
            continue
        if n_words > args.max_answer_words:
            removed["answer_too_long"] += 1
            continue

        if is_bad_text(ans):
            removed["bad_text_pattern"] += 1
            continue

        step_like = looks_step_like(ans)
        final_signal = has_final_signal(ans)

        if not step_like and not final_signal:
            removed["not_step_like_and_no_final_signal"] += 1
            continue

        if not step_like:
            removed["not_step_like"] += 1
            continue

        if not final_signal:
            removed["missing_final_signal_only_count"] += 1

        kept.append(item)
        seen_ids.add(sid)

    os.makedirs(os.path.dirname(args.output_jsonl), exist_ok=True)
    write_jsonl(args.output_jsonl, kept)

    print(f"output_total = {len(kept)}")
    print(f"removed_total = {sum(v for k, v in removed.items() if not k.endswith('_only_count'))}")
    print("removed_breakdown =", dict(removed))


if __name__ == "__main__":
    main()