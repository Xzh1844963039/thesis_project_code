# gap_repro/eval_math_benchmark_chat_qwen25_official.py
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import random
import re
from typing import Any, Dict, List, Optional, Union

import pandas as pd
import torch
import yaml
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from peft import PeftModel
except Exception:
    PeftModel = None

from sympy import N, simplify
from sympy.parsing.latex import parse_latex
from sympy.parsing.sympy_parser import parse_expr


# ============================================================
# Prompt
# ============================================================
SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."


def build_qwen25_math_cot_prompt(tokenizer, question: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question.strip()},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


# ============================================================
# Local parquet MATH loader
# ============================================================
def _iter_parquet_files(root_dir: str, split: str) -> List[str]:
    split = (split or "test").lower()
    want = "test-00000-of-00001.parquet" if split.startswith("test") else "train-00000-of-00001.parquet"

    out = []
    for r, _ds, fs in os.walk(root_dir):
        for name in fs:
            if name == want:
                out.append(os.path.join(r, name))
    out.sort()
    return out


def load_local_math_parquet(
    root_dir: str,
    split: str,
    max_samples: int,
    seed: int,
    shuffle: bool,
) -> List[Dict[str, Any]]:
    files = _iter_parquet_files(root_dir, split=split)
    if not files:
        raise FileNotFoundError(f"No parquet files found under {root_dir} for split={split}")

    rows: List[Dict[str, Any]] = []
    for fp in files:
        df = pd.read_parquet(fp)
        for _, r in df.iterrows():
            problem = str(r.get("problem", "")).strip()
            solution = str(r.get("solution", "")).strip()
            if not problem or not solution:
                continue
            rows.append(
                {
                    "idx": len(rows),
                    "problem": problem,
                    "solution": solution,
                    "gold_answer": extract_gold_answer_from_solution(solution),
                    "level": r.get("level"),
                    "type": r.get("type"),
                    "src_file": fp,
                }
            )

    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(rows)

    if max_samples > 0:
        rows = rows[:max_samples]

    return rows


# ============================================================
# Answer extraction / normalization
# ============================================================
def find_last_boxed_content(text: str) -> Optional[str]:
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
    t = re.sub(r"\\tfrac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"(\1)/(\2)", t)
    t = re.sub(r"\\dfrac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"(\1)/(\2)", t)
    return t


def strip_string(string: str) -> str:
    string = str(string).strip()
    string = string.replace("\n", "")
    string = string.rstrip(".").rstrip("。")
    string = string.replace("\\!", "")
    string = string.replace("tfrac", "frac").replace("dfrac", "frac")
    string = string.replace("\\left", "").replace("\\right", "")
    string = string.replace("\\{", "{").replace("\\}", "}")
    string = re.sub(r"\\text\{(.*?)\}", r"\1", string)
    string = re.sub(r"\\mathrm\{(.*?)\}", r"\1", string)
    string = string.replace("\\$", "").replace("$", "")
    string = string.replace("\\(", "").replace("\\)", "")
    string = string.replace("\\[", "").replace("\\]", "")
    string = string.replace("\\%", "%")
    string = string.replace("∞", "\\infty")
    string = string.replace("−", "-")

    # 去掉非常轻微的自然语言尾巴
    string = re.sub(r"^(theansweris|answeris)", "", string.replace(" ", "").lower()) if False else string

    if len(string) == 0:
        return string

    # x=..., y=... 这种只在左边很短时去掉
    if len(string.split("=")) == 2 and len(string.split("=")[0].strip()) <= 2:
        string = string.split("=")[1]

    # .5 -> 0.5
    if string.startswith("."):
        string = "0" + string

    string = re.sub(r"\\sqrt(\w+)", r"\\sqrt{\1}", string)
    string = latex_frac_to_slash(string)
    string = re.sub(r"\s+", "", string)
    return string


def normalize_answer(ans: str) -> str:
    t = (ans or "").strip()
    if not t:
        return ""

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
    t = re.sub(r"\s+", " ", t).strip()

    return strip_string(t)


def extract_gold_answer_from_solution(solution: str) -> str:
    solution = (solution or "").strip()
    if not solution:
        return ""

    boxed = find_last_boxed_content(solution)
    if boxed:
        out = normalize_answer(boxed)
        if out:
            return out

    m = re.search(
        r"(Final Answer|Answer|The answer is|final answer is)\s*[:：]?\s*(.+)$",
        solution,
        flags=re.I | re.S,
    )
    if m:
        out = normalize_answer(m.group(2))
        if out:
            return out

    nums = re.findall(r"-?\d*\.?\d+(?:/\d+)?%?", solution.replace(",", ""))
    if nums:
        return normalize_answer(nums[-1])

    return normalize_answer(solution)


def extract_pred_answer(text: str) -> str:
    t = (text or "").strip()
    if not t:
        return ""

    boxed = find_last_boxed_content(t)
    if boxed:
        out = normalize_answer(boxed)
        if out:
            return out

    m = re.search(
        r"(Final Answer|Answer|The answer is|final answer is)\s*[:：]?\s*(.+)$",
        t,
        flags=re.I | re.S,
    )
    if m:
        out = normalize_answer(m.group(2))
        if out:
            return out

    nums = re.findall(r"-?\d*\.?\d+(?:/\d+)?%?", t.replace(",", ""))
    if nums:
        return normalize_answer(nums[-1])

    return normalize_answer(t)


# ============================================================
# Equivalence
# ============================================================
def parse_digits(num: Union[str, float, int]) -> Optional[float]:
    s = str(num).replace(",", "").strip()
    try:
        if s.endswith("%"):
            return float(s[:-1]) / 100.0
        return float(s)
    except Exception:
        return None


def is_digit(num: Union[str, float, int]) -> bool:
    return parse_digits(num) is not None


def numeric_equal(prediction: float, reference: float) -> bool:
    return math.isclose(reference, prediction, rel_tol=1e-4, abs_tol=1e-8)


def symbolic_equal(a: str, b: str) -> bool:
    def _parse(s: str):
        for f in (parse_latex, parse_expr):
            try:
                return f(s.replace("\\\\", "\\"))
            except Exception:
                try:
                    return f(s)
                except Exception:
                    pass
        return s

    a_obj = _parse(a)
    b_obj = _parse(b)

    try:
        if str(a_obj) == str(b_obj) or a_obj == b_obj:
            return True
    except Exception:
        pass

    try:
        if hasattr(a_obj, "equals") and a_obj.equals(b_obj):
            return True
    except Exception:
        pass

    try:
        if simplify(a_obj - b_obj) == 0:
            return True
    except Exception:
        pass

    try:
        if numeric_equal(float(N(a_obj)), float(N(b_obj))):
            return True
    except Exception:
        pass

    return False


def _timeout_worker(q, a: str, b: str):
    try:
        q.put(symbolic_equal(a, b))
    except Exception:
        q.put(False)


def call_with_timeout(a: str, b: str, timeout: int = 2) -> bool:
    q = mp.Queue()
    p = mp.Process(target=_timeout_worker, args=(q, a, b))
    p.start()
    p.join(timeout)

    if p.is_alive():
        p.terminate()
        p.join()
        return False

    return q.get() if not q.empty() else False


def math_equal(prediction: Union[bool, float, str], reference: Union[float, str]) -> bool:
    if prediction is None or reference is None:
        return False

    pred = normalize_answer(str(prediction))
    ref = normalize_answer(str(reference))

    if not pred or not ref:
        return False

    if pred == ref:
        return True

    try:
        if is_digit(pred) and is_digit(ref):
            pred_num = parse_digits(pred)
            ref_num = parse_digits(ref)
            if pred_num is not None and ref_num is not None and numeric_equal(pred_num, ref_num):
                return True
    except Exception:
        pass

    # 如果两边都是等式，比较移项后的等价性
    if pred.count("=") == 1 and ref.count("=") == 1:
        try:
            pl, pr = pred.split("=")
            rl, rr = ref.split("=")
            lhs_pred = f"({pl.strip()}) - ({pr.strip()})"
            lhs_ref = f"({rl.strip()}) - ({rr.strip()})"
            if symbolic_equal(lhs_pred, lhs_ref) or symbolic_equal(f"-({lhs_pred})", lhs_ref):
                return True
        except Exception:
            pass

    return bool(call_with_timeout(pred, ref, timeout=2))


# ============================================================
# Model loading
# ============================================================
@torch.no_grad()
def load_model_and_tokenizer(
    *,
    model_path: Optional[str] = None,
    base_model_path: Optional[str] = None,
    lora_dir: Optional[str] = None,
):
    assert model_path or (base_model_path and lora_dir)

    tok_path = base_model_path if base_model_path else model_path
    tokenizer = AutoTokenizer.from_pretrained(tok_path, use_fast=True, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    if base_model_path and lora_dir:
        if PeftModel is None:
            raise RuntimeError("peft not installed, but lora loading requested")
        base = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=True,
        )
        model = PeftModel.from_pretrained(base, lora_dir)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=True,
        )

    model.eval()
    return model, tokenizer


# ============================================================
# Generation
# ============================================================
def _get_terminators(tokenizer) -> List[int]:
    term_ids = []
    if tokenizer.eos_token_id is not None:
        term_ids.append(tokenizer.eos_token_id)

    for tok in ["<|im_end|>", "<|endoftext|>"]:
        try:
            tid = tokenizer.convert_tokens_to_ids(tok)
            if tid is not None and tid != tokenizer.unk_token_id and tid not in term_ids:
                term_ids.append(tid)
        except Exception:
            pass
    return term_ids


def generate_one(
    model,
    tokenizer,
    question: str,
    max_new_tokens: int,
) -> str:
    prompt = build_qwen25_math_cot_prompt(tokenizer, question)

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False,
    )

    if torch.cuda.is_available():
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
    else:
        inputs = {k: v for k, v in inputs.items()}

    input_len = inputs["input_ids"].shape[1]
    terminators = _get_terminators(tokenizer)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            num_beams=1,
            max_new_tokens=int(max_new_tokens),
            repetition_penalty=1.0,
            use_cache=True,
            eos_token_id=terminators if terminators else tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )

    gen_ids = out[0][input_len:]
    text = tokenizer.decode(gen_ids, skip_special_tokens=False)

    # 轻量截断：如果已经出现完整 boxed，就尽量截到 boxed 结束，减少后面胡言乱语干扰
    boxed = find_last_boxed_content(text)
    if boxed is not None:
        last_boxed_start = max(text.rfind(r"\boxed{"), text.rfind(r"\fbox{"))
        if last_boxed_start >= 0:
            prefix = text[:last_boxed_start]
            # 重新找 boxed 完整结束位置
            tag = r"\boxed{" if text.rfind(r"\boxed{") >= text.rfind(r"\fbox{") else r"\fbox{"
            i = last_boxed_start + len(tag)
            brace = 1
            j = i
            while j < len(text):
                ch = text[j]
                if ch == "{":
                    brace += 1
                elif ch == "}":
                    brace -= 1
                    if brace == 0:
                        text = text[: j + 1]
                        break
                j += 1

    # 去掉特殊结束符
    text = text.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    return text


# ============================================================
# Utilities
# ============================================================
def load_yaml(fp: str) -> Dict[str, Any]:
    with open(fp, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_paths(cfg: Dict[str, Any], model_key: str, mode: Optional[str]):
    model_cfg = cfg["models"][model_key]
    base_model_path = model_cfg["model_name_or_path"]

    if mode is None:
        return {
            "base_model_path": None,
            "lora_dir": None,
            "model_path": base_model_path,
            "save_dir": os.path.join("./out", f"benchmark_{model_key}_original"),
        }

    if mode not in {"base", "final"}:
        raise ValueError(f"Unsupported mode: {mode}")

    lora_dir = model_cfg["base_output_dir"] if mode == "base" else model_cfg["final_output_dir"]
    save_dir = os.path.join("./out", f"benchmark_{model_key}_{mode}")
    return {
        "base_model_path": base_model_path,
        "lora_dir": lora_dir,
        "model_path": None,
        "save_dir": save_dir,
    }


def ensure_dir(d: str):
    os.makedirs(d, exist_ok=True)


def save_jsonl(fp: str, rows: List[Dict[str, Any]]):
    ensure_dir(os.path.dirname(fp))
    with open(fp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", type=str, required=True)
    parser.add_argument("--model_key", type=str, choices=["qwen25_math_1p5b", "qwen25_math_7b"], required=True)
    parser.add_argument("--mode", type=str, choices=["base", "final"], default=None)
    parser.add_argument("--max_samples", type=int, default=None, help="Optional override for benchmark_max_samples")
    parser.add_argument("--no_shuffle", action="store_true", help="If set, disable shuffle for current run")
    args = parser.parse_args()

    cfg = load_yaml(args.cfg)
    eval_cfg = cfg["eval"]
    seed = int(eval_cfg.get("seed", cfg.get("seed", 42)))
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    path_info = build_paths(cfg, args.model_key, args.mode)

    model, tokenizer = load_model_and_tokenizer(
        model_path=path_info["model_path"],
        base_model_path=path_info["base_model_path"],
        lora_dir=path_info["lora_dir"],
    )

    math_root = cfg["paths"]["math_data_root"]
    split = str(eval_cfg.get("benchmark_split", "test"))
    max_samples = int(args.max_samples) if args.max_samples is not None else int(eval_cfg.get("benchmark_max_samples", 500))
    shuffle = False if args.no_shuffle else bool(eval_cfg.get("benchmark_shuffle", True))
    max_new_tokens = int(eval_cfg.get("max_new_tokens_benchmark", 1024))

    rows = load_local_math_parquet(
        root_dir=math_root,
        split=split,
        max_samples=max_samples,
        seed=seed,
        shuffle=shuffle,
    )

    results = []
    correct = 0

    mode_name = "original" if args.mode is None else args.mode
    run_name = f"{args.model_key}.{mode_name}.n{len(rows)}"
    save_dir = path_info["save_dir"]
    ensure_dir(save_dir)
    pred_fp = os.path.join(save_dir, f"{run_name}.predictions.jsonl")
    sum_fp = os.path.join(save_dir, f"{run_name}.summary.json")

    for ex in tqdm(rows, desc=run_name):
        question = ex["problem"]
        gold_solution = ex["solution"]
        gold_answer = ex["gold_answer"]

        pred_text = generate_one(
            model=model,
            tokenizer=tokenizer,
            question=question,
            max_new_tokens=max_new_tokens,
        )
        pred_answer = extract_pred_answer(pred_text)

        is_correct = math_equal(pred_answer, gold_answer)
        correct += int(is_correct)

        results.append(
            {
                "idx": ex["idx"],
                "problem": question,
                "pred_text": pred_text,
                "pred_answer": pred_answer,
                "gold_answer": gold_answer,
                "gold_solution": gold_solution,
                "correct": bool(is_correct),
                "level": ex.get("level"),
                "type": ex.get("type"),
                "src_file": ex.get("src_file"),
            }
        )

    acc = correct / max(1, len(results))
    summary = {
        "cfg": args.cfg,
        "model_key": args.model_key,
        "mode": mode_name,
        "n": len(results),
        "correct": correct,
        "accuracy": acc,
        "seed": seed,
        "split": split,
        "shuffle": shuffle,
        "max_new_tokens_benchmark": max_new_tokens,
    }

    save_jsonl(pred_fp, results)
    with open(sum_fp, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()