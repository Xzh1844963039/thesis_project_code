# -*- coding: utf-8 -*-
"""
make_sft_from_gapaware_compact_cot.py

用途：
- 从 gapaware 输出（gapaware_math_train.jsonl）构造“主线实验”训练数据
- 训练目标仍然包含 CoT，但会把 teacher 的长 CoT 压缩成 compact CoT
- 这是专门为 Qwen1.5-1.8B 这类小模型准备的版本

适用场景（1.8B 主线实验）：
- 训练时：Question -> compact CoT + Final Answer
- 测试时：只给 Question，让学生自己生成 compact CoT + Final Answer
- 评分时：只看最终答案是否正确

为什么要 compact：
- 1.8B 模型直接学习很长、很啰嗦的 teacher CoT，通常不稳定
- compact CoT 更贴近“小模型学关键推理骨架”的目标
"""

import argparse
import json
import os
import random
import re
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


def save_jsonl(rows: List[Dict], path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def train_dev_split(
    examples: List[Dict],
    dev_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[Dict], List[Dict]]:
    rng = random.Random(seed)
    idx = list(range(len(examples)))
    rng.shuffle(idx)
    n_dev = int(len(idx) * dev_ratio)
    dev_idx = set(idx[:n_dev])

    train, dev = [], []
    for i, ex in enumerate(examples):
        (dev if i in dev_idx else train).append(ex)
    return train, dev


def _normalize_step_text(s: str) -> str:
    """
    清理单个 step 的格式，尽量让输出更适合 1.8B 学习。
    """
    t = (s or "").strip()
    if not t:
        return ""

    # 去掉已有 Step 前缀，后面统一重新编号
    t = re.sub(r"^\s*Step\s*\d+\s*:\s*", "", t, flags=re.I)

    # 压空白
    t = t.replace("\r", " ").replace("\n", " ")
    t = re.sub(r"\s+", " ", t).strip()

    # 去掉过于口语化的前缀（轻量处理）
    t = re.sub(r"^(Therefore|Thus|So|Hence)\s*,?\s*", "", t, flags=re.I)

    return t.strip()


def _truncate_text(s: str, max_chars: int) -> str:
    t = (s or "").strip()
    if len(t) <= max_chars:
        return t
    return t[:max_chars].rstrip() + " ..."


def build_compact_reasoning(
    steps: List[str],
    *,
    max_steps: int = 3,
    max_chars_per_step: int = 180,
) -> str:
    """
    把 teacher steps 压成 compact CoT：
    - 最多保留前 max_steps 步
    - 每步最长 max_chars_per_step
    - 输出统一为：
      Step 1: ...
      Step 2: ...
    """
    kept: List[str] = []
    for s in steps:
        s2 = _normalize_step_text(s)
        if not s2:
            continue
        s2 = _truncate_text(s2, max_chars_per_step)
        kept.append(s2)
        if len(kept) >= max_steps:
            break

    out = []
    for i, s in enumerate(kept, start=1):
        out.append(f"Step {i}: {s}")
    return "\n".join(out).strip()


def make_compact_cot_examples(
    gapaware_jsonl: str,
    mode: str,  # "base" or "final"
    *,
    max_steps: int = 3,
    max_chars_per_step: int = 180,
) -> List[Dict]:
    """
    生成适用于 1.8B 的 compact CoT SFT 数据。

    输入（训练时 user）：
      Problem

    输出（训练时 assistant）：
      [Reasoning]
      Step 1: ...
      Step 2: ...
      ...
      [Final Answer]
      #### <gold>
    """
    assert mode in ("base", "final")
    out: List[Dict] = []

    for r in iter_jsonl(gapaware_jsonl):
        q = (r.get("question") or "").strip()
        gold = (r.get("gold_answer") or "").strip()
        steps = (((r.get(mode) or {}).get("steps")) or [])

        if not q or not gold:
            continue
        if not isinstance(steps, list) or len(steps) == 0:
            continue

        compact_reasoning = build_compact_reasoning(
            steps,
            max_steps=max_steps,
            max_chars_per_step=max_chars_per_step,
        )
        if not compact_reasoning:
            continue

        # 这里明确说明：这是给 1.8B 小模型的 compact CoT 格式
        user = (
            "Solve the following math problem.\n\n"
            "This training format is designed for a SMALL student model (e.g. Qwen1.5-1.8B).\n"
            "Use a SHORT, STRUCTURED reasoning chain.\n\n"
            "Return strictly in this format:\n"
            "[Reasoning]\n"
            "Step 1: ...\n"
            "Step 2: ...\n"
            "Step 3: ...\n"
            "[Final Answer]\n"
            "#### <answer>\n\n"
            f"Problem:\n{q}\n"
        )

        assistant = (
            "[Reasoning]\n"
            f"{compact_reasoning}\n"
            "[Final Answer]\n"
            f"#### {gold}"
        )

        ex = {
            "id": r.get("id", None),
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a helpful math solver for a SMALL student model setting. "
                        "Keep reasoning concise, structured, and easy to follow."
                    ),
                },
                {"role": "user", "content": user},
                {"role": "assistant", "content": assistant},
            ],
        }
        out.append(ex)

    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gapaware_jsonl", required=True)
    p.add_argument("--out_prefix", default="./out/sft_compact_cot_3000")
    p.add_argument("--dev_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)

    # 适用于 1.8B 的 compact CoT 默认参数
    p.add_argument("--max_steps", type=int, default=3)
    p.add_argument("--max_chars_per_step", type=int, default=180)

    args = p.parse_args()

    for mode in ("base", "final"):
        ex = make_compact_cot_examples(
            args.gapaware_jsonl,
            mode=mode,
            max_steps=args.max_steps,
            max_chars_per_step=args.max_chars_per_step,
        )
        train, dev = train_dev_split(ex, dev_ratio=args.dev_ratio, seed=args.seed)
        save_jsonl(train, f"{args.out_prefix}.{mode}.train.jsonl")
        save_jsonl(dev, f"{args.out_prefix}.{mode}.dev.jsonl")
        print(f"[{mode}] total={len(ex)} train={len(train)} dev={len(dev)}")


if __name__ == "__main__":
    main()
