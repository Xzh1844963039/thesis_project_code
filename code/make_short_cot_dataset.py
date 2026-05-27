#gap_repro/make_short_cot_dataset.py
import argparse
import json
import re
from pathlib import Path


BOXED_RE = re.compile(r'\\boxed\s*{')
FBOX_RE = re.compile(r'\\fbox\s*{')

FLUFF_PATTERNS = [
    r"^Let's think step by step[:,]?\s*",
    r"^We need to .*?[.:]\s*",
    r"^We have\s+that\s+",
    r"^Thus[, ]+",
    r"^Therefore[, ]+",
    r"^So[, ]+",
    r"^Hence[, ]+",
    r"^Now[, ]+",
    r"^Next[, ]+",
    r"^Then[, ]+",
    r"^Finally[, ]+",
    r"^This means that\s+",
]

DROP_LINE_PATTERNS = [
    r"^\s*$",
    r"^\[asy\]$",
    r"^\[/asy\]$",
    r"^\s*unitsize",
    r"^\s*draw\(",
    r"^\s*label\(",
    r"^\s*dot\(",
]


def extract_last_boxed(text: str):
    for key in [r"\boxed{", r"\fbox{"]:
        idx = text.rfind(key)
        if idx == -1:
            continue
        start = idx + len(key)
        depth = 1
        i = start
        while i < len(text):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    return text[idx:i + 1]
            i += 1
    return None


def clean_line(line: str) -> str:
    line = line.strip()
    if not line:
        return ""

    for p in DROP_LINE_PATTERNS:
        if re.search(p, line):
            return ""

    line = re.sub(r"\s+", " ", line)

    for p in FLUFF_PATTERNS:
        line = re.sub(p, "", line, flags=re.I)

    line = line.strip(" -:;,.")
    return line.strip()


def split_reasoning(text: str):
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()

    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    units = []

    if len(paras) >= 2:
        for p in paras:
            lines = [clean_line(x) for x in p.split("\n")]
            p2 = " ".join([x for x in lines if x])
            if p2:
                units.append(p2)
    else:
        lines = [clean_line(x) for x in text.split("\n")]
        text2 = " ".join([x for x in lines if x])
        sents = re.split(r"(?<=[.!?。])\s+", text2)
        units = [clean_line(s) for s in sents if clean_line(s)]

    dedup = []
    seen = set()
    for u in units:
        key = re.sub(r"\s+", " ", u).strip().lower()
        if not key:
            continue
        if key in seen:
            continue
        seen.add(key)
        dedup.append(u)
    return dedup


def keep_best_units(units, boxed, max_units=5, max_chars=900):
    if not units:
        return boxed if boxed else ""

    scored = []
    for i, u in enumerate(units):
        score = 0

        if i == 0:
            score += 2
        if i >= len(units) - 2:
            score += 3

        if "=" in u or r"\frac" in u or r"\sqrt" in u or "$" in u:
            score += 2
        if re.search(r"\d", u):
            score += 1
        if "answer" in u.lower() or "boxed" in u.lower():
            score -= 2

        scored.append((score, i, u))

    # 优先保留开头 1 条 + 结尾 2 条 + 中间高分条
    selected_idx = set()
    selected_idx.add(0)
    if len(units) >= 2:
        selected_idx.add(len(units) - 1)
    if len(units) >= 3:
        selected_idx.add(len(units) - 2)

    remain = sorted(scored, key=lambda x: (-x[0], x[1]))
    for _, i, _ in remain:
        if len(selected_idx) >= min(max_units, len(units)):
            break
        selected_idx.add(i)

    chosen = [units[i] for i in sorted(selected_idx)]

    out = []
    cur = 0
    for u in chosen:
        if cur + len(u) > max_chars and len(out) >= 2:
            break
        out.append(u)
        cur += len(u)

    text = "\n\n".join(out).strip()

    if boxed:
        if boxed not in text:
            if text:
                text += "\n\nTherefore, the final answer is " + boxed + "."
            else:
                text = "Therefore, the final answer is " + boxed + "."

    return text.strip()


def shorten_answer(answer: str, max_units=5, max_chars=900):
    answer = (answer or "").strip()
    if not answer:
        return answer

    boxed = extract_last_boxed(answer)
    units = split_reasoning(answer)
    short = keep_best_units(units, boxed, max_units=max_units, max_chars=max_chars)

    if not short:
        short = boxed if boxed else answer[:max_chars]

    if boxed and boxed not in short:
        short = short.rstrip() + "\n\nTherefore, the final answer is " + boxed + "."

    return short.strip()


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_jsonl", type=str, required=True)
    parser.add_argument("--output_jsonl", type=str, required=True)
    parser.add_argument("--max_units", type=int, default=5)
    parser.add_argument("--max_chars", type=int, default=900)
    args = parser.parse_args()

    rows = list(read_jsonl(args.input_jsonl))
    out_rows = []

    orig_chars = 0
    new_chars = 0

    for row in rows:
        new_row = dict(row)
        ans = (row.get("answer") or "").strip()
        short_ans = shorten_answer(ans, max_units=args.max_units, max_chars=args.max_chars)
        new_row["answer"] = short_ans

        orig_chars += len(ans)
        new_chars += len(short_ans)
        out_rows.append(new_row)

    Path(args.output_jsonl).parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_jsonl, out_rows)

    print("=" * 80)
    print(f"input rows        : {len(rows)}")
    print(f"avg orig chars    : {orig_chars / max(len(rows), 1):.2f}")
    print(f"avg short chars   : {new_chars / max(len(rows), 1):.2f}")
    print(f"compression ratio : {new_chars / max(orig_chars, 1):.4f}")
    print(f"output path       : {args.output_jsonl}")
    print("=" * 80)


if __name__ == "__main__":
    main()