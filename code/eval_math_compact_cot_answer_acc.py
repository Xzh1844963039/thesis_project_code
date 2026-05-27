# -*- coding: utf-8 -*-
"""
eval_math_compact_cot_answer_acc.py

用途：
- 主线 benchmark 评测脚本
- 只给题目，让模型自己生成 compact CoT + Final Answer
- 最终只按答案是否正确计分

适用场景（1.8B 主线实验）：
- 模型：Qwen1.5-1.8B 这类小模型
- 目标：验证“用 compact CoT 训练后，学生自己解题能力是否提升”

说明：
- 这个脚本是 1.8B 版本，prompt 明确要求“短、结构化、最多 3 步”
- 后面如果你换更大模型，可以单独换一版 prompt，不要和这版混用
"""

import argparse
import os
import re
from typing import Dict, List, Optional

import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

try:
    from peft import PeftModel
except Exception:
    PeftModel = None


def _find_last_boxed_content(text: str) -> Optional[str]:
    if not text:
        return None
    candidates = [r"\boxed{", r"\fbox{"]
    last_pos = -1
    last_tag = None
    for tag in candidates:
        p = text.rfind(tag)
        if p > last_pos:
            last_pos = p
            last_tag = tag
    if last_pos < 0 or last_tag is None:
        return None

    i = last_pos + len(last_tag)
    brace = 1
    start = i
    j = i
    while j < len(text):
        ch = text[j]
        if ch == "{":
            brace += 1
        elif ch == "}":
            brace -= 1
            if brace == 0:
                return text[start:j]
        j += 1
    return None


def _strip_outer_math(s: str) -> str:
    t = (s or "").strip()
    if (t.startswith("$") and t.endswith("$")) and len(t) >= 2:
        t = t[1:-1].strip()
    t = re.sub(r"^\s*\\\(\s*", "", t)
    t = re.sub(r"\s*\\\)\s*$", "", t)
    t = re.sub(r"^\s*\\\[\s*", "", t)
    t = re.sub(r"\s*\\\]\s*$", "", t)
    return t.strip()


def _latex_frac_to_slash(s: str) -> str:
    t = s
    for _ in range(4):
        t2 = re.sub(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"\1/\2", t)
        if t2 == t:
            break
        t = t2
    return t


def norm_math_answer(ans: str) -> str:
    t = (ans or "").strip()
    if not t:
        return ""

    if "####" in t:
        t = t.split("####")[-1].strip()

    boxed = _find_last_boxed_content(t)
    if boxed is not None and boxed.strip():
        t = boxed.strip()

    t = _strip_outer_math(t)
    t = t.replace("\n", " ").replace("\r", " ")
    t = re.sub(r"\s+", " ", t).strip()

    t = t.replace(r"\,", "").replace(r"\!", "").replace(r"\ ", " ")
    t = t.replace(r"\left", "").replace(r"\right", "")
    t = _latex_frac_to_slash(t)

    t = re.sub(r"[\.。]\s*$", "", t).strip()
    t = re.sub(r"\s+", " ", t).strip()
    return t


def extract_final_answer(gen: str) -> str:
    t = (gen or "").strip()
    if not t:
        return ""

    # 优先从 [Final Answer] 后提取
    m = re.search(r"\[Final Answer\](.*)$", t, flags=re.S | re.I)
    if m:
        cand = m.group(1).strip()
        cand_norm = norm_math_answer(cand)
        if cand_norm:
            return cand_norm

    # 再找 ####
    m2 = re.search(r"####\s*([^\n\r]+)", t)
    if m2:
        cand = m2.group(1).strip()
        cand_norm = norm_math_answer(cand)
        if cand_norm:
            return cand_norm

    boxed = _find_last_boxed_content(t)
    if boxed:
        return norm_math_answer(boxed)

    # 兜底：最后一个数字/分数
    tokens = re.findall(r"(-?\d+\s*/\s*\d+|-?\d+\.\d+|-?\d+)", t.replace(",", ""))
    if tokens:
        return norm_math_answer(tokens[-1])

    return ""


def load_math_parquet_rows(root_dir: str, split: str, max_samples: int) -> List[Dict]:
    split = split.lower()
    fname = "train-00000-of-00001.parquet" if split.startswith("train") else "test-00000-of-00001.parquet"

    files = []
    for r, _ds, fs in os.walk(root_dir):
        for f in fs:
            if f == fname:
                files.append(os.path.join(r, f))
    files.sort()

    rows: List[Dict] = []
    for fp in files:
        df = pd.read_parquet(fp)
        for _, rr in df.iterrows():
            problem = str(rr.get("problem", "")).strip()
            solution = str(rr.get("solution", "")).strip()
            if not problem or not solution:
                continue

            boxed = _find_last_boxed_content(solution)
            if boxed:
                gold = norm_math_answer(boxed)
            else:
                gold = norm_math_answer(solution)

            if not gold:
                continue

            rows.append({"problem": problem, "gold": gold})
            if max_samples > 0 and len(rows) >= max_samples:
                return rows

    return rows


@torch.no_grad()
def load_model_and_tokenizer(
    *,
    model_path: Optional[str] = None,
    base_model_path: Optional[str] = None,
    lora_dir: Optional[str] = None,
):
    assert model_path or (base_model_path and lora_dir), "Provide model_path OR (base_model_path & lora_dir)."

    tok_path = base_model_path if base_model_path else model_path
    tok = AutoTokenizer.from_pretrained(tok_path, use_fast=True, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    if base_model_path and lora_dir:
        if PeftModel is None:
            raise RuntimeError("peft not installed. Run: pip install -U peft")
        base = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=True,
        )
        model = PeftModel.from_pretrained(base, lora_dir)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=True,
        )

    model.eval()
    return tok, model


def build_prompt(tok, question: str) -> str:
    """
    这版 prompt 明确是 1.8B 用的：
    - 要求 reasoning 短
    - 最多 3 步
    - 最终输出必须有 [Final Answer] + ####
    """
    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful math solver for a SMALL student model setting. "
                "Use SHORT, STRUCTURED reasoning. Keep at most 3 steps."
            ),
        },
        {
            "role": "user",
            "content": (
                "Solve the following math problem.\n\n"
                "This prompt format is designed for a SMALL model such as Qwen1.5-1.8B.\n"
                "Use SHORT reasoning with at most 3 steps.\n\n"
                "Return strictly in this format:\n"
                "[Reasoning]\n"
                "Step 1: ...\n"
                "Step 2: ...\n"
                "Step 3: ...\n"
                "[Final Answer]\n"
                "#### <answer>\n\n"
                f"Problem:\n{question}\n"
            ),
        },
    ]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def main(
    *,
    data_root: str,
    split: str,
    max_samples: int,
    debug_n: int,
    max_new_tokens: int,
    model_path: Optional[str] = None,
    base_model_path: Optional[str] = None,
    lora_dir: Optional[str] = None,
):
    tok, model = load_model_and_tokenizer(
        model_path=model_path,
        base_model_path=base_model_path,
        lora_dir=lora_dir,
    )

    rows = load_math_parquet_rows(data_root, split=split, max_samples=max_samples)

    correct = 0
    total = 0

    for r in rows:
        q = r["problem"]
        gold = r["gold"]

        prompt = build_prompt(tok, q)
        inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=1024)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        out = model.generate(
            **inputs,
            do_sample=False,
            num_beams=1,
            max_new_tokens=max_new_tokens,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
        )

        gen = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        pred = extract_final_answer(gen)

        total += 1
        if pred and pred == gold:
            correct += 1

        if total <= debug_n:
            print("-----")
            print("GOLD:", gold)
            print("GEN :", gen.replace("\n", " ")[:300])
            print("PRED:", pred)

    acc = correct / total if total else 0.0
    tag = model_path if model_path else f"lora={lora_dir}"
    print({"model": tag, "split": split, "n": total, "correct": correct, "acc": acc})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True)
    p.add_argument("--split", default="test", choices=["train", "test"])
    p.add_argument("--max_samples", type=int, default=200)
    p.add_argument("--debug_n", type=int, default=3)

    # 适用于 1.8B 的默认生成长度：不要太长
    p.add_argument("--max_new_tokens", type=int, default=96)

    p.add_argument("--model_path", default=None)
    p.add_argument("--base_model_path", default=None)
    p.add_argument("--lora_dir", default=None)
    args = p.parse_args()

    main(
        data_root=args.data_root,
        split=args.split,
        max_samples=args.max_samples,
        debug_n=args.debug_n,
        max_new_tokens=args.max_new_tokens,
        model_path=args.model_path,
        base_model_path=args.base_model_path,
        lora_dir=args.lora_dir,
    )
