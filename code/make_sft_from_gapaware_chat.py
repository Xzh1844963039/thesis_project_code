import argparse
import json
import os
import random
from typing import Any, Dict, Iterable, List, Tuple


def iter_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception:
                continue


def join_steps(steps: List[str]) -> str:
    return "\n".join([s.strip() for s in steps if s and s.strip()]).strip()


def train_dev_split(examples: List[Dict], dev_ratio: float = 0.1, seed: int = 42) -> Tuple[List[Dict], List[Dict]]:
    rng = random.Random(seed)
    idx = list(range(len(examples)))
    rng.shuffle(idx)
    n_dev = int(len(idx) * dev_ratio)
    dev_idx = set(idx[:n_dev])

    train, dev = [], []
    for i, ex in enumerate(examples):
        (dev if i in dev_idx else train).append(ex)
    return train, dev


def save_jsonl(rows: List[Dict], path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def make_chat_sft_examples(gapaware_jsonl: str, mode: str) -> List[Dict]:
    """
    mode: base / final
    输出格式（每条）：
      {
        "id": ...,
        "messages": [
           {"role":"system","content":"..."},
           {"role":"user","content":"..."},
           {"role":"assistant","content":"#### <gold>"}
        ]
      }

    user content 会包含：Problem + Reasoning（来自 base/final steps）
    assistant content 只输出：#### <gold_answer>
    """
    assert mode in ("base", "final")
    out: List[Dict] = []

    for r in iter_jsonl(gapaware_jsonl):
        q = (r.get("question") or "").strip()
        gold = (r.get("gold_answer") or "").strip()
        if not q or not gold:
            continue

        steps = (((r.get(mode) or {}).get("steps")) or [])
        if not isinstance(steps, list) or not steps:
            continue
        reasoning = join_steps(steps)

        # 强约束：训练时就让 assistant 只输出 ####
        # gold_answer 在你的 pipeline 里已经是抽取后的短答案（如 98, 9/7, 0）
        assistant = "#### " + gold

        user = (
            "You will be given a math problem and a worked solution (reasoning). "
            "Your task is to output ONLY the final answer.\n\n"
            "Output format MUST be exactly:\n"
            "#### <answer>\n\n"
            f"Problem:\n{q}\n\n"
            f"Reasoning:\n{reasoning}\n"
        )

        ex = {
            "id": r.get("id", None),
            "messages": [
                {"role": "system", "content": "You are a helpful math solver. Follow formatting rules exactly."},
                {"role": "user", "content": user},
                {"role": "assistant", "content": assistant},
            ],
        }
        out.append(ex)

    return out


def main(gapaware_jsonl: str, out_prefix: str, dev_ratio: float, seed: int):
    for mode in ("base", "final"):
        ex = make_chat_sft_examples(gapaware_jsonl, mode=mode)
        train, dev = train_dev_split(ex, dev_ratio=dev_ratio, seed=seed)
        save_jsonl(train, f"{out_prefix}.{mode}.train.jsonl")
        save_jsonl(dev, f"{out_prefix}.{mode}.dev.jsonl")
        print(f"[{mode}] total={len(ex)} train={len(train)} dev={len(dev)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gapaware_jsonl", required=True)
    p.add_argument("--out_prefix", default="./out/sft_chat")
    p.add_argument("--dev_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    main(args.gapaware_jsonl, args.out_prefix, args.dev_ratio, args.seed)
