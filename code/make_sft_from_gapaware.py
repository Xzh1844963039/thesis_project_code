# make_sft_from_gapaware.py
import argparse
import json
import random
import re
from typing import Dict, Iterable, List, Tuple


def _join_steps(steps: List[str]) -> str:
    return "\n".join([s.strip() for s in steps if s and s.strip()]).strip()


def extract_gsm8k_final_number(ans_text: str) -> str:
    """
    GSM8K gold 常见：... #### 42
    否则抽最后一个数字（支持负数/小数）
    """
    t = (ans_text or "").strip()
    if "####" in t:
        t = t.split("####")[-1].strip()
    nums = re.findall(r"-?\d+(?:\.\d+)?", t.replace(",", ""))
    return nums[-1] if nums else ""


def build_prompt(question: str, reasoning: str) -> str:
    q = (question or "").strip()
    r = (reasoning or "").strip()
    return (
        "Question: " + q + "\n\n"
        + "Reasoning:\n" + (r + "\n\n" if r else "\n\n")
        + "Answer:"
    )


def iter_gapaware_rows(path: str) -> Iterable[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception:
                continue


def make_sft_examples(gapaware_jsonl: str, mode: str) -> List[Dict]:
    """
    mode: base / final
    输出 answer 统一为：#### <number>（对齐 GSM8K & 评测）
    """
    assert mode in ("base", "final")
    out: List[Dict] = []

    for r in iter_gapaware_rows(gapaware_jsonl):
        q = (r.get("question") or "").strip()
        gold = (r.get("gold_answer") or "").strip()
        steps = (((r.get(mode) or {}).get("steps")) or [])

        if not q or not gold or not isinstance(steps, list):
            continue

        num = extract_gsm8k_final_number(gold)
        if not num:
            continue

        reasoning = _join_steps(steps)
        prompt = build_prompt(q, reasoning)

        out.append({
            "id": r.get("id", None),
            "prompt": prompt,
            "answer": "#### " + num,   # ✅ 关键：强制格式
        })

    return out


def train_dev_split(examples: List[Dict], dev_ratio: float = 0.1, seed: int = 42) -> Tuple[List[Dict], List[Dict]]:
    rng = random.Random(seed)
    idx = list(range(len(examples)))
    rng.shuffle(idx)
    n_dev = int(len(idx) * dev_ratio)
    dev_set = set(idx[:n_dev])

    train, dev = [], []
    for i, ex in enumerate(examples):
        (dev if i in dev_set else train).append(ex)
    return train, dev


def save_jsonl(rows: List[Dict], path: str):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main(gapaware_jsonl: str, out_prefix: str, dev_ratio: float, seed: int):
    for mode in ("base", "final"):
        ex = make_sft_examples(gapaware_jsonl, mode=mode)
        train, dev = train_dev_split(ex, dev_ratio=dev_ratio, seed=seed)
        save_jsonl(train, f"{out_prefix}.{mode}.train.jsonl")
        save_jsonl(dev, f"{out_prefix}.{mode}.dev.jsonl")
        print(f"[{mode}] total={len(ex)} train={len(train)} dev={len(dev)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gapaware_jsonl", required=True)
    p.add_argument("--out_prefix", default="./out/sft")
    p.add_argument("--dev_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    main(args.gapaware_jsonl, args.out_prefix, args.dev_ratio, args.seed)
