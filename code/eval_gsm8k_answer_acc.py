# eval_gsm8k_answer_acc.py
import json
import re
from typing import Dict, List

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


def extract_hash_num(text: str) -> str:
    t = (text or "").strip().replace(",", "")
    m = re.search(r"####\s*([-]?\d+(?:\.\d+)?)", t)
    return m.group(1).strip() if m else ""


def extract_last_num(text: str) -> str:
    t = (text or "").strip().replace(",", "")
    nums = re.findall(r"-?\d+(?:\.\d+)?", t)
    return nums[-1].strip() if nums else ""


def norm_intlike(s: str) -> str:
    s = (s or "").strip()
    if not s:
        return ""
    try:
        v = float(s)
        if abs(v - int(v)) < 1e-9:
            return str(int(v))
        return str(v)
    except Exception:
        return s


def load_gsm8k_jsonl(path: str, max_samples: int = -1) -> List[Dict]:
    rows: List[Dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_samples > 0 and i >= max_samples:
                break
            obj = json.loads(line)
            q = (obj.get("question") or "").strip()
            a = (obj.get("answer") or "").strip()
            if q and a:
                rows.append({"question": q, "answer": a})
    return rows


@torch.no_grad()
def main(model_path: str, data_path: str, max_samples: int = 200, debug_n: int = 5):
    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )
    model.eval()

    rows = load_gsm8k_jsonl(data_path, max_samples=max_samples)

    correct = 0
    total = 0

    for r in rows:
        q = r["question"]
        gold_raw = r["answer"]
        gold = extract_hash_num(gold_raw) or extract_last_num(gold_raw)
        gold = norm_intlike(gold)

        # ✅ 关键：强制只输出最终格式，减少中间数字污染
        user_msg = (
            "Return ONLY the final numeric answer. No reasoning, no words.\n"
            "Output format must be exactly:\n"
            "#### <number>\n\n"
            f"Problem:\n{q}\n"
        )
        messages = [{"role": "user", "content": user_msg}]
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=1024)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        out = model.generate(
            **inputs,
            do_sample=False,
            num_beams=1,
            max_new_tokens=16,   # ✅ 足够输出 "#### 70000"
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
        )

        gen = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

        pred = extract_hash_num(gen)
        if not pred:
            pred = extract_last_num(gen)
        pred = norm_intlike(pred)

        total += 1
        if pred and pred == gold:
            correct += 1

        if total <= debug_n:
            print("-----")
            print("GOLD(num):", gold)
            print("GEN(raw):", gen.replace("\n", " ")[:200])
            print("PRED(num):", pred)

    acc = correct / total if total else 0.0
    print(json.dumps({"model": model_path, "n": total, "correct": correct, "acc": acc}, ensure_ascii=False))


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--data_path", required=True)
    p.add_argument("--max_samples", type=int, default=200)
    p.add_argument("--debug_n", type=int, default=5)
    args = p.parse_args()
    main(args.model_path, args.data_path, max_samples=args.max_samples, debug_n=args.debug_n)
