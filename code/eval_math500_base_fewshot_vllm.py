##gap_repro/eval_math500_base_fewshot_vllm.py
import argparse
import json
import math
import os
import re
from typing import Any, Dict, List, Optional

from tqdm import tqdm
from vllm import LLM, SamplingParams

from sympy import N, simplify
from sympy.parsing.latex import parse_latex
from sympy.parsing.sympy_parser import parse_expr


# ============================================================
# Strict public-reproduction style for Qwen2.5-Math BASE models:
# - MATH-500
# - few-shot CoT prompting
# - pass@1
# - completion mode (not chat/instruct mode)
# ============================================================

FEWSHOT_EXAMPLES = [
    {
        "question": "Find the value of $x$ that satisfies the equation $4x+5=6x+7$.",
        "cot": "We solve the linear equation step by step.\nSubtract $4x$ from both sides to get $5=2x+7$.\nSubtract $7$ from both sides to get $-2=2x$.\nDivide both sides by $2$ to get $x=-1$.\nTherefore, the final answer is $\\boxed{-1}$."
    },
    {
        "question": "If a right triangle has legs of length $3$ and $4$, what is the length of the hypotenuse?",
        "cot": "Use the Pythagorean theorem.\nIf the legs are $3$ and $4$, then the hypotenuse is $\\sqrt{3^2+4^2}=\\sqrt{9+16}=\\sqrt{25}=5$.\nTherefore, the final answer is $\\boxed{5}$."
    },
    {
        "question": "What is the sum of the first $10$ positive integers?",
        "cot": "The sum of the first $n$ positive integers is $\\frac{n(n+1)}{2}$.\nFor $n=10$, the sum is $\\frac{10\\cdot11}{2}=55$.\nTherefore, the final answer is $\\boxed{55}$."
    },
    {
        "question": "Expand $(x+2)^2$.",
        "cot": "Use the identity $(a+b)^2=a^2+2ab+b^2$.\nSo $(x+2)^2=x^2+2(x)(2)+2^2=x^2+4x+4$.\nTherefore, the final answer is $\\boxed{x^2+4x+4}$."
    }
]


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    return rows


def save_json(obj: Dict[str, Any], path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def save_jsonl(rows: List[Dict[str, Any]], path: str):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def build_fewshot_prompt(question: str) -> str:
    parts = []
    parts.append("Solve the following math problem. Reason step by step, and put the final answer within \\boxed{}.\n")
    for ex in FEWSHOT_EXAMPLES:
        parts.append(f"Problem: {ex['question']}\nSolution: {ex['cot']}\n")
    parts.append(f"Problem: {question.strip()}\nSolution:")
    return "\n".join(parts)


def find_last_boxed_content(text: str) -> Optional[str]:
    if not text:
        return None

    candidates = [r"\\boxed{", r"\\fbox{"]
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


def strip_outer_math(s: str) -> str:
    t = (s or "").strip()
    if (t.startswith("$") and t.endswith("$")) and len(t) >= 2:
        t = t[1:-1].strip()
    t = re.sub(r"^\s*\\\(\s*", "", t)
    t = re.sub(r"\s*\\\)\s*$", "", t)
    t = re.sub(r"^\s*\\\[\s*", "", t)
    t = re.sub(r"\s*\\\]\s*$", "", t)
    return t.strip()


def latex_frac_to_slash(s: str) -> str:
    t = s
    for _ in range(8):
        t2 = re.sub(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"(\1)/(\2)", t)
        if t2 == t:
            break
        t = t2
    t = re.sub(r"\\frac\s*([\-+]?\d+)\s*([\-+]?\d+)", r"(\1)/(\2)", t)
    return t


def normalize_answer(ans: str) -> str:
    t = (ans or "").strip()
    if not t:
        return ""

    if "####" in t:
        t = t.split("####")[-1].strip()

    boxed = find_last_boxed_content(t)
    if boxed is not None and boxed.strip():
        t = boxed.strip()

    t = strip_outer_math(t)
    t = t.replace("\n", " ").replace("\r", " ")
    t = re.sub(r"\s+", " ", t).strip()

    t = t.replace(r"\,", "").replace(r"\!", "").replace(r"\ ", " ")
    t = t.replace(r"\left", "").replace(r"\right", "")
    t = latex_frac_to_slash(t)

    t = re.sub(r"[\.。]\s*$", "", t).strip()
    t = re.sub(r"\s+", "", t).strip()
    t = re.sub(r"^\(([^()]+)\)$", r"\1", t)

    return t


def extract_pred_answer(text: str) -> str:
    t = (text or "").strip()
    if not t:
        return ""

    boxed = find_last_boxed_content(t)
    if boxed is not None and boxed.strip():
        return normalize_answer(boxed)

    m = re.search(r"(Final Answer|Answer)\s*[:：]\s*([^\n\r]+)", t, flags=re.I)
    if m:
        return normalize_answer(m.group(2))

    tokens = re.findall(r"(-?\d+\s*/\s*\d+|-?\d+\.\d+|-?\d+)", t)
    if tokens:
        return normalize_answer(tokens[-1])

    lines = [x.strip() for x in t.splitlines() if x.strip()]
    if lines:
        return normalize_answer(lines[-1])

    return ""


def parse_digits(num: str):
    s = str(num).replace(",", "")
    try:
        return float(s)
    except Exception:
        return None


def safe_sympy_parse(expr_str: str):
    s = (expr_str or "").strip()
    if not s:
        return None

    try:
        return parse_latex(s)
    except Exception:
        pass

    try:
        s2 = s.replace("^", "**")
        return parse_expr(s2, evaluate=True)
    except Exception:
        return None


def math_equal(pred: str, gold: str) -> bool:
    p = normalize_answer(pred)
    g = normalize_answer(gold)

    if not p or not g:
        return False

    if p == g:
        return True

    pf = parse_digits(p)
    gf = parse_digits(g)
    if pf is not None and gf is not None:
        return math.isclose(pf, gf, rel_tol=1e-4, abs_tol=1e-8)

    pe = safe_sympy_parse(p)
    ge = safe_sympy_parse(g)
    if pe is not None and ge is not None:
        try:
            diff = simplify(pe - ge)
            if diff == 0:
                return True
            val = complex(N(diff))
            if abs(val) < 1e-8:
                return True
        except Exception:
            pass

    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--save_dir", type=str, required=True)

    parser.add_argument("--max_samples", type=int, default=500)

    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_new_tokens", type=int, default=2048)

    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.90)
    parser.add_argument("--max_model_len", type=int, default=4096)
    parser.add_argument("--swap_space", type=float, default=8)

    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    rows = load_jsonl(args.data_path)
    rows = rows[:args.max_samples]

    prompts = [build_fewshot_prompt(r["problem"]) for r in rows]

    llm = LLM(
        model=args.model_path,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        swap_space=args.swap_space,
        trust_remote_code=True,
    )

    sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_new_tokens,
        n=1,
    )

    outputs = llm.generate(prompts, sampling_params)

    pred_rows: List[Dict[str, Any]] = []
    correct_cnt = 0

    for ex, out in tqdm(list(zip(rows, outputs)), total=len(rows), desc="scoring"):
        gold = (ex.get("answer") or "").strip()
        text = out.outputs[0].text
        pred = extract_pred_answer(text)
        correct = math_equal(pred, gold)

        if correct:
            correct_cnt += 1

        pred_rows.append(
            {
                "id": ex.get("id"),
                "subject": ex.get("subject"),
                "level": ex.get("level"),
                "unique_id": ex.get("unique_id"),
                "problem": ex.get("problem"),
                "gold_answer": gold,
                "prediction_text": text,
                "pred_answer": pred,
                "correct": bool(correct),
            }
        )

    accuracy = correct_cnt / len(rows)

    summary = {
        "model_path": args.model_path,
        "data_path": args.data_path,
        "n_questions": len(rows),
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_new_tokens": args.max_new_tokens,
        "max_model_len": args.max_model_len,
        "metric": "pass@1",
        "accuracy": accuracy,
    }

    save_jsonl(pred_rows, os.path.join(args.save_dir, "predictions.jsonl"))
    save_json(summary, os.path.join(args.save_dir, "summary.json"))

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()