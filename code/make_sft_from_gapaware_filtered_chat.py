#gap_repro/make_sft_from_gapaware_filtered_chat.py
import argparse
import json
import os
import random
from typing import Any, Dict, List


def get_any(d: Dict[str, Any], *keys, default=None):
    for k in keys:
        if isinstance(d, dict) and k in d and d[k] is not None:
            return d[k]
    return default


def get_nested_any(d: Dict[str, Any], paths: List[List[str]], default=None):
    for path in paths:
        cur = d
        ok = True
        for k in path:
            if not isinstance(cur, dict) or k not in cur:
                ok = False
                break
            cur = cur[k]
        if ok and cur is not None:
            return cur
    return default


def normalize_steps(x) -> List[str]:
    if x is None:
        return []
    if isinstance(x, list):
        out = []
        for it in x:
            if isinstance(it, str):
                s = it.strip()
                if s:
                    out.append(s)
            elif isinstance(it, dict):
                s = str(get_any(it, "text", "step", default="")).strip()
                if s:
                    out.append(s)
        return out
    if isinstance(x, str):
        s = x.strip()
        return [s] if s else []
    return []


def build_reasoning_text(steps: List[str]) -> str:
    return "\n".join([s.strip() for s in steps if str(s).strip()]).strip()


def to_chat_record(question: str, reasoning: str, answer: str) -> Dict[str, Any]:
    assistant = reasoning.strip()
    if answer:
        if assistant:
            assistant += f"\n\nFinal Answer: {answer.strip()}"
        else:
            assistant = f"Final Answer: {answer.strip()}"

    return {
        "messages": [
            {"role": "user", "content": question.strip()},
            {"role": "assistant", "content": assistant.strip()},
        ]
    }


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def extract_question(obj: Dict[str, Any]) -> str:
    return str(get_any(obj, "question", "problem", default="") or "").strip()


def extract_gold_answer(obj: Dict[str, Any]) -> str:
    return str(
        get_any(obj, "gold_answer", "answer", default="")
        or get_nested_any(obj, [["base", "answer"], ["final", "answer"]], default="")
        or ""
    ).strip()


def extract_steps(obj: Dict[str, Any], mode: str) -> List[str]:
    if mode == "base":
        return normalize_steps(
            get_nested_any(obj, [["base", "steps"]], default=get_any(obj, "base_steps", default=[]))
        )
    else:
        return normalize_steps(
            get_nested_any(obj, [["final", "steps"]], default=get_any(obj, "final_steps", default=[]))
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gapaware_jsonl", type=str, required=True)
    ap.add_argument("--out_prefix", type=str, required=True)
    ap.add_argument("--dev_ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--top_k", type=int, default=400)
    ap.add_argument("--mode", type=str, default="base", choices=["base", "final"])
    args = ap.parse_args()

    random.seed(args.seed)
    os.makedirs(os.path.dirname(args.out_prefix) or ".", exist_ok=True)

    data = load_jsonl(args.gapaware_jsonl)

    kept = []
    for obj in data:
        q = extract_question(obj)
        ans = extract_gold_answer(obj)
        steps = extract_steps(obj, args.mode)

        if not q or not ans or not steps:
            continue

        kept.append({
            "question": q,
            "gold_answer": ans,
            "reasoning": build_reasoning_text(steps),
        })

    random.shuffle(kept)

    if args.top_k > 0:
        kept = kept[:args.top_k]

    n_total = len(kept)
    n_dev = int(n_total * args.dev_ratio)
    dev = kept[:n_dev]
    train = kept[n_dev:]

    train_path = f"{args.out_prefix}.{args.mode}.train.jsonl"
    dev_path = f"{args.out_prefix}.{args.mode}.dev.jsonl"

    with open(train_path, "w", encoding="utf-8") as f:
        for x in train:
            f.write(json.dumps(to_chat_record(x["question"], x["reasoning"], x["gold_answer"]), ensure_ascii=False) + "\n")

    with open(dev_path, "w", encoding="utf-8") as f:
        for x in dev:
            f.write(json.dumps(to_chat_record(x["question"], x["reasoning"], x["gold_answer"]), ensure_ascii=False) + "\n")

    print(f"[{args.mode}] total_input={len(data)} kept={n_total} train={len(train)} dev={len(dev)}")
    print(f"saved: {train_path}")
    print(f"saved: {dev_path}")


if __name__ == "__main__":
    main()