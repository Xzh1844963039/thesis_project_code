from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import random
import re
import time
from typing import Any, Dict, List, Optional, Union

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import pandas as pd
import yaml
from tqdm import tqdm
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

from sympy import N, simplify
from sympy.parsing.latex import parse_latex
from sympy.parsing.sympy_parser import parse_expr


SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."


def load_yaml(fp: str) -> Dict[str, Any]:
    with open(fp, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir(d: str):
    os.makedirs(d, exist_ok=True)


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
    string = string.replace(",", "")

    if len(string) == 0:
        return string

    if len(string.split("=")) == 2 and len(string.split("=")[0].strip()) <= 2:
        string = string.split("=")[1]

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
                    "gold_answer": None,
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

    for r in rows:
        r["gold_answer"] = extract_gold_answer_from_solution(r["solution"])

    return rows


def build_model_and_lora_paths(cfg: Dict[str, Any], model_key: str, mode: Optional[str]):
    model_cfg = cfg["models"][model_key]
    model_path = model_cfg["model_name_or_path"]

    if mode is None:
        save_dir = os.path.join("./out", f"benchmark_official_vllm_{model_key}_original")
        lora_path = None
    elif mode == "base":
        save_dir = os.path.join("./out", f"benchmark_official_vllm_{model_key}_base")
        lora_path = model_cfg["base_output_dir"]
    elif mode == "final":
        save_dir = os.path.join("./out", f"benchmark_official_vllm_{model_key}_final")
        lora_path = model_cfg["final_output_dir"]
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    return model_path, lora_path, save_dir


def load_done_ids(pred_fp: str) -> set:
    done = set()
    if not os.path.exists(pred_fp):
        return done
    with open(pred_fp, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                done.add(int(obj["idx"]))
            except Exception:
                continue
    return done


def append_jsonl(fp: str, rows: List[Dict[str, Any]]):
    ensure_dir(os.path.dirname(fp))
    with open(fp, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", type=str, required=True)
    parser.add_argument("--model_key", choices=["qwen25_math_1p5b", "qwen25_math_7b"], required=True)
    parser.add_argument("--mode", choices=["base", "final"], default=None)

    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.90)
    parser.add_argument("--max_num_seqs", type=int, default=64)
    parser.add_argument("--max_model_len", type=int, default=32768)
    parser.add_argument("--chunk_size", type=int, default=256)
    parser.add_argument("--resume", action="store_true")

    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--no_shuffle", action="store_true")
    parser.add_argument("--max_new_tokens", type=int, default=None)

    args = parser.parse_args()

    cfg = load_yaml(args.cfg)
    eval_cfg = cfg["eval"]

    seed = int(args.seed) if args.seed is not None else int(eval_cfg.get("seed", cfg.get("seed", 0)))
    random.seed(seed)

    split = str(eval_cfg.get("benchmark_split", "test"))
    max_samples = int(args.max_samples) if args.max_samples is not None else int(eval_cfg.get("benchmark_max_samples", -1))
    shuffle = False if args.no_shuffle else bool(eval_cfg.get("benchmark_shuffle", False))
    max_new_tokens = int(args.max_new_tokens) if args.max_new_tokens is not None else int(eval_cfg.get("max_new_tokens_benchmark", 16384))

    model_path, lora_path, save_dir = build_model_and_lora_paths(cfg, args.model_key, args.mode)
    math_root = cfg["paths"]["math_data_root"]
    ensure_dir(save_dir)

    rows = load_local_math_parquet(
        root_dir=math_root,
        split=split,
        max_samples=max_samples,
        seed=seed,
        shuffle=shuffle,
    )

    mode_name = "original" if args.mode is None else args.mode
    run_name = f"{args.model_key}.{mode_name}.n{len(rows)}"
    pred_fp = os.path.join(save_dir, f"{run_name}.predictions.jsonl")
    sum_fp = os.path.join(save_dir, f"{run_name}.summary.json")

    if not args.resume:
        if os.path.exists(pred_fp):
            os.remove(pred_fp)
        if os.path.exists(sum_fp):
            os.remove(sum_fp)

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        use_fast=True,
        trust_remote_code=True,
    )

    llm = LLM(
        model=model_path,
        tokenizer=model_path,
        trust_remote_code=True,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=args.max_num_seqs,
        max_model_len=args.max_model_len,
        dtype="float16",
        enforce_eager=False,
        enable_lora=(lora_path is not None),
        max_lora_rank=64,
    )

    sampling_params = SamplingParams(
        n=1,
        temperature=0.0,
        top_p=1.0,
        top_k=1,
        max_tokens=max_new_tokens,
    )

    done_ids = load_done_ids(pred_fp) if args.resume else set()
    pending_rows = [x for x in rows if x["idx"] not in done_ids]

    print(f"[model_path] {model_path}", flush=True)
    print(f"[lora_path] {lora_path}", flush=True)
    print(f"[save_dir] {save_dir}", flush=True)
    print(f"[split] {split}", flush=True)
    print(f"[seed] {seed}", flush=True)
    print(f"[n_total] {len(rows)}", flush=True)
    print(f"[n_done] {len(done_ids)}", flush=True)
    print(f"[n_pending] {len(pending_rows)}", flush=True)
    print(f"[shuffle] {shuffle}", flush=True)
    print(f"[max_new_tokens] {max_new_tokens}", flush=True)
    print(f"[max_model_len] {args.max_model_len}", flush=True)
    print(f"[tensor_parallel_size] {args.tensor_parallel_size}", flush=True)

    lora_request = None
    if lora_path is not None:
        if not os.path.exists(lora_path):
            raise FileNotFoundError(f"LoRA adapter path not found: {lora_path}")
        lora_request = LoRARequest(
            f"{args.model_key}_{mode_name}",
            1,
            lora_path,
        )

    t0 = time.time()

    for start in tqdm(range(0, len(pending_rows), args.chunk_size), desc=run_name):
        chunk = pending_rows[start:start + args.chunk_size]
        prompts = [build_qwen25_math_cot_prompt(tokenizer, ex["problem"]) for ex in chunk]
        outputs = llm.generate(prompts, sampling_params, lora_request=lora_request)

        save_rows = []
        for ex, out in zip(chunk, outputs):
            pred_text = out.outputs[0].text if out.outputs else ""
            pred_answer = extract_pred_answer(pred_text)
            is_correct = math_equal(pred_answer, ex["gold_answer"])

            save_rows.append(
                {
                    "idx": ex["idx"],
                    "problem": ex["problem"],
                    "pred_text": pred_text,
                    "pred_answer": pred_answer,
                    "gold_answer": ex["gold_answer"],
                    "gold_solution": ex["solution"],
                    "correct": bool(is_correct),
                    "level": ex.get("level"),
                    "type": ex.get("type"),
                    "src_file": ex.get("src_file"),
                }
            )

        append_jsonl(pred_fp, save_rows)

    results = []
    with open(pred_fp, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            results.append(json.loads(line))

    results = sorted(results, key=lambda x: x["idx"])
    correct = sum(int(x["correct"]) for x in results)
    acc = correct / max(1, len(results))

    time_used = time.time() - t0
    summary = {
        "cfg": args.cfg,
        "model_key": args.model_key,
        "mode": mode_name,
        "backend": "vllm",
        "n": len(results),
        "correct": correct,
        "accuracy": acc,
        "seed": seed,
        "split": split,
        "shuffle": shuffle,
        "max_new_tokens_benchmark": max_new_tokens,
        "tensor_parallel_size": args.tensor_parallel_size,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_num_seqs": args.max_num_seqs,
        "max_model_len": args.max_model_len,
        "chunk_size": args.chunk_size,
        "resume": bool(args.resume),
        "time_use_in_second": round(time_used, 2),
        "time_use_in_minute": round(time_used / 60.0, 2),
    }

    with open(sum_fp, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()