import argparse
import json
import math
import multiprocessing
import os
import re
import sys
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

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

THIS_DIR = os.path.abspath(os.path.dirname(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

PROJ_ROOT = os.path.abspath(os.path.join(THIS_DIR, "."))
if PROJ_ROOT not in sys.path:
    sys.path.insert(0, PROJ_ROOT)

from src.data_io import load_pairs


SYSTEM_PROMPT = "You are a math solver. Use the provided reasoning only to determine the final answer."


# ============================================================
# IO
# ============================================================
def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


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


def resolve_gapaware_jsonl(cfg: Dict[str, Any], model_key: str) -> str:
    paths = cfg.get("paths", {})
    if model_key == "qwen25_math_1p5b":
        return paths.get("gapaware_jsonl_1p5b", paths.get("gapaware_jsonl", ""))
    if model_key == "qwen25_math_7b":
        return paths.get("gapaware_jsonl_7b", paths.get("gapaware_jsonl", ""))
    return paths.get("gapaware_jsonl", "")


def load_gapaware_rows(path: str, seed: int) -> List[Dict[str, Any]]:
    rows = [obj for obj in iter_jsonl(path)]
    # 保持和你当前逻辑一致：shuffle 后再截 max_samples
    import random
    random.Random(seed).shuffle(rows)
    return rows


# ============================================================
# Gold loading (robust: prefer id -> gold, fallback question -> gold)
# ============================================================
def build_gold_maps(math_data_root: str, split: str, max_samples: int = -1) -> Tuple[Dict[int, str], Dict[str, str]]:
    dataset_cfg = {
        "name": "math_parquet_local",
        "path": math_data_root,
        "split": split,
        "max_samples": max_samples,
        "question_field": "problem",
        "solution_field": "solution",
    }
    pairs = load_pairs(dataset_cfg)

    id2gold: Dict[int, str] = {}
    q2gold: Dict[str, str] = {}
    for ex in pairs:
        ex_id = int(ex["id"])
        q = (ex.get("question") or "").strip()
        a = normalize_answer(ex.get("answer") or "")
        if a:
            id2gold[ex_id] = a
            if q:
                q2gold[q] = a
    return id2gold, q2gold


# ============================================================
# Common
# ============================================================
def join_steps(steps: List[str]) -> str:
    return "\n".join([s.strip() for s in steps if s and s.strip()]).strip()


# ============================================================
# Answer normalization / extraction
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

    # \frac{a}{b} -> (a)/(b)
    for _ in range(8):
        t2 = re.sub(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"(\1)/(\2)", t)
        if t2 == t:
            break
        t = t2

    # \frac12 -> (1)/(2)
    t = re.sub(r"\\frac\s*([\-+]?\d+)\s*([\-+]?\d+)", r"(\1)/(\2)", t)

    return t


def strip_string(string: str) -> str:
    string = str(string).strip()
    string = string.replace("\n", "")
    string = string.rstrip(".")
    string = string.replace("\\!", "")
    string = string.replace("tfrac", "frac").replace("dfrac", "frac")
    string = string.replace("\\left", "").replace("\\right", "")
    string = string.replace("\\{", "{").replace("\\}", "}")
    string = re.sub(r"\\text\{.*?\}$", "", string).strip()
    string = string.replace("\\$", "").replace("$", "")
    string = string.replace("\\(", "").replace("\\)", "")
    string = re.sub(r"\\text\{(.*?)\}", r"\1", string)
    for key in ["x=", "y=", "z=", "x\\in", "y\\in", "z\\in", "x\\to", "y\\to", "z\\to"]:
        string = string.replace(key, "")
    string = string.replace("\\emptyset", r"{}")
    string = string.replace("(-\\infty,\\infty)", "\\mathbb{R}")
    string = string.replace("\\%", "").replace("%", "")
    string = string.replace(" .", " 0.").replace("{.", "{0.")
    if len(string) == 0:
        return string
    if string[0] == ".":
        string = "0" + string
    if len(string.split("=")) == 2 and len(string.split("=")[0]) <= 2:
        string = string.split("=")[1]
    string = re.sub(r"\\sqrt(\w+)", r"\\sqrt{\1}", string)
    string = string.replace(" ", "")
    string = latex_frac_to_slash(string)
    string = re.sub(r"^\(([^()]+)\)$", r"\1", string)
    return string


def normalize_answer(ans: str) -> str:
    t = (ans or "").strip()
    if not t:
        return ""

    boxed = find_last_boxed_content(t)
    if boxed is not None and boxed.strip():
        t = boxed.strip()

    if "####" in t:
        t = t.split("####")[-1].strip()

    t = strip_outer_math(t)
    t = t.replace("\n", " ").replace("\r", " ")
    t = re.sub(r"\s+", " ", t).strip()
    t = t.replace(r"\,", "").replace(r"\!", "").replace(r"\ ", " ")
    t = t.replace(r"\left", "").replace(r"\right", "")
    t = latex_frac_to_slash(t)
    t = re.sub(r"[\.。]\s*$", "", t).strip()
    t = re.sub(r"\s+", " ", t).strip()

    return strip_string(t)


def extract_boxed_inner_from_continuation(continuation: str) -> str:
    t = (continuation or "").strip()
    if not t:
        return ""

    t = t.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()

    bad_prefixes = [
        "assistant",
        "user",
        "system",
        "<|im_start|>",
        "<|im_end|>",
    ]
    low = t.lower()
    for bp in bad_prefixes:
        if low.startswith(bp):
            return ""

    # 关键：按 brace 平衡截断，而不是遇到第一个 } 就停
    out = []
    depth = 0

    for ch in t:
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            if depth == 0:
                break
            depth -= 1
            out.append(ch)
        elif ch in "\n\r":
            if out and depth == 0:
                break
            out.append(ch)
        else:
            out.append(ch)

    text = "".join(out).strip()
    text = re.sub(r"\s*\\\]\s*$", "", text).strip()
    text = re.sub(r"\s*\\\)\s*$", "", text).strip()

    return normalize_answer(text)


# ============================================================
# Equivalence
# ============================================================
def parse_digits(num: Union[str, float, int]) -> Optional[float]:
    s = str(num).replace(",", "")
    try:
        return float(s)
    except Exception:
        if s.endswith("%"):
            s = s[:-1]
            try:
                return float(s) / 100
            except Exception:
                return None
    return None


def is_digit(num: Union[str, float, int]) -> bool:
    return parse_digits(num) is not None


def numeric_equal(prediction: float, reference: float) -> bool:
    return math.isclose(reference, prediction, rel_tol=1e-4)


def symbolic_equal(a: str, b: str) -> bool:
    def _parse(s: str):
        for f in [parse_latex, parse_expr]:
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
    q = multiprocessing.Queue()
    p = multiprocessing.Process(target=_timeout_worker, args=(q, a, b))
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
            if pred_num is not None and ref_num is not None:
                if numeric_equal(pred_num, ref_num):
                    return True
    except Exception:
        pass

    if pred.count("=") == 1 and ref.count("=") == 1:
        try:
            pl, pr = pred.split("=")
            rl, rr = ref.split("=")
            lhs_pred = f"{pl.strip()} - ({pr.strip()})"
            lhs_ref = f"{rl.strip()} - ({rr.strip()})"
            if symbolic_equal(lhs_pred, lhs_ref) or symbolic_equal(f"-({lhs_pred})", lhs_ref):
                return True
        except Exception:
            pass

    return bool(call_with_timeout(pred, ref, timeout=2))


# ============================================================
# Model loading
# ============================================================
def resolve_model_paths(cfg: Dict[str, Any], model_key: str, train_mode: Optional[str]):
    model_cfg = cfg["models"][model_key]
    base_model_path = model_cfg["model_name_or_path"]

    if train_mode is None:
        return {
            "base_model_path": None,
            "lora_dir": None,
            "model_path": base_model_path,
            "tag": f"{model_key}_original",
        }

    assert train_mode in ("base", "final")
    lora_dir = model_cfg[f"{train_mode}_output_dir"]
    return {
        "base_model_path": base_model_path,
        "lora_dir": lora_dir,
        "model_path": None,
        "tag": f"{model_key}_{train_mode}cot",
    }


@torch.no_grad()
def load_model_and_tokenizer(
    *,
    model_path: Optional[str] = None,
    base_model_path: Optional[str] = None,
    lora_dir: Optional[str] = None,
):
    assert model_path or (base_model_path and lora_dir), \
        "Provide model_path OR (base_model_path and lora_dir)."

    tok_path = base_model_path if base_model_path else model_path
    tok = AutoTokenizer.from_pretrained(tok_path, use_fast=True, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    dtype = torch.float16 if torch.cuda.is_available() else None

    if base_model_path and lora_dir:
        if PeftModel is None:
            raise RuntimeError("peft not installed. Please install peft first.")
        base = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            trust_remote_code=True,
            dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        model = PeftModel.from_pretrained(base, lora_dir)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
        )

    model.eval()
    return tok, model


# ============================================================
# Prompt
# ============================================================
def build_reasoning_conditioned_prompt(tokenizer, question: str, reasoning: str) -> Tuple[str, str]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "You are given a math problem and a worked reasoning process.\n"
                "The reasoning is already complete.\n"
                "Do NOT repeat the reasoning.\n"
                "Do NOT explain.\n"
                "Do NOT solve again.\n"
                "Return only the final answer in boxed form.\n\n"
                f"Problem:\n{question.strip()}\n\n"
                f"Worked reasoning:\n{reasoning.strip()}\n"
            ),
        },
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    assistant_prefix = r"\boxed{"
    prompt = prompt + assistant_prefix
    return prompt, assistant_prefix


# ============================================================
# Main
# ============================================================
@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", required=True)
    parser.add_argument("--model_key", choices=["qwen25_math_1p5b", "qwen25_math_7b"], required=True)
    parser.add_argument("--train_mode", choices=["base", "final"], default=None)
    parser.add_argument("--reasoning_mode", choices=["base", "final"], required=True)
    args = parser.parse_args()

    cfg = load_yaml(args.cfg)
    eval_cfg = cfg["eval"]
    math_root = cfg["paths"]["math_data_root"]

    resolved = resolve_model_paths(cfg, args.model_key, args.train_mode)

    tok, model = load_model_and_tokenizer(
        model_path=resolved["model_path"],
        base_model_path=resolved["base_model_path"],
        lora_dir=resolved["lora_dir"],
    )

    gapaware_jsonl = resolve_gapaware_jsonl(cfg, args.model_key)
    if not gapaware_jsonl or not os.path.exists(gapaware_jsonl):
        raise FileNotFoundError(f"gapaware_jsonl not found for {args.model_key}: {gapaware_jsonl}")

    target_samples = int(eval_cfg.get("reasoning_max_samples", 0))
    seed = int(eval_cfg.get("seed", 42))
    max_new_tokens = int(eval_cfg.get("max_new_tokens_reasoning", 16))
    debug_n = int(eval_cfg.get("debug_n", 1))

    rows = load_gapaware_rows(gapaware_jsonl, seed=seed)

    # 关键修正：test reasoning eval 用 test split，并优先 id 对齐
    id2gold, q2gold = build_gold_maps(
        math_data_root=math_root,
        split=str(eval_cfg.get("reasoning_split", "test")),
        max_samples=-1,
    )

    train_tag = "original" if args.train_mode is None else f"{args.train_mode}cot"
    tag = f"{args.model_key}_{train_tag}_reasoning_{args.reasoning_mode}"

    correct = 0
    total = 0
    seen = 0
    skipped = 0
    extract_failed = 0
    nonempty_generation_n = 0
    total_generated_tokens = 0
    gold_lookup_miss = 0
    gold_by_id_hit = 0
    gold_by_question_hit = 0

    save_rows = []

    pbar_total = target_samples if target_samples > 0 else len(rows)
    pbar = tqdm(total=pbar_total, desc=f"eval {tag}", ncols=120)

    for r in rows:
        if target_samples > 0 and total >= target_samples:
            break

        seen += 1

        ex_id = r.get("id", None)
        q = (r.get("question") or "").strip()
        steps = (((r.get(args.reasoning_mode) or {}).get("steps")) or [])
        reasoning = join_steps(steps)

        if not q or not reasoning:
            skipped += 1
            continue

        gold = ""
        if ex_id is not None:
            try:
                ex_id_int = int(ex_id)
                gold = id2gold.get(ex_id_int, "")
                if gold:
                    gold_by_id_hit += 1
            except Exception:
                pass

        if not gold and q:
            gold = q2gold.get(q, "")
            if gold:
                gold_by_question_hit += 1

        if not gold:
            gold_lookup_miss += 1
            gold = normalize_answer((r.get("gold_answer") or "").strip())

        if not gold:
            skipped += 1
            continue

        prompt, assistant_prefix = build_reasoning_conditioned_prompt(tok, q, reasoning)

        inputs = tok(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048,
            add_special_tokens=False,
        )
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        prompt_len = inputs["input_ids"].shape[1]

        out = model.generate(
            **inputs,
            do_sample=False,
            num_beams=1,
            max_new_tokens=max_new_tokens,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
            use_cache=True,
        )

        gen_ids = out[0][prompt_len:]
        continuation = tok.decode(gen_ids, skip_special_tokens=True).strip()
        generated_tokens = int(gen_ids.shape[0])
        total_generated_tokens += generated_tokens

        if continuation:
            nonempty_generation_n += 1

        pred = extract_boxed_inner_from_continuation(continuation)
        full_generation = assistant_prefix + continuation

        if not pred:
            extract_failed += 1

        ok = bool(math_equal(pred, gold)) if pred else False

        total += 1
        if ok:
            correct += 1

        save_rows.append(
            {
                "id": ex_id,
                "question": q,
                "gold_answer": gold,
                "pred_answer": pred,
                "correct": ok,
                "reasoning_mode": args.reasoning_mode,
                "train_mode": args.train_mode if args.train_mode is not None else "original",
                "continuation": continuation,
                "generation": full_generation,
                "generated_tokens": generated_tokens,
            }
        )

        if total <= debug_n:
            print("-----")
            print("ID  :", ex_id)
            print("GOLD:", gold)
            print("PRED:", pred)
            print("OK  :", ok)
            print("CONT:", continuation.replace("\n", " ")[:300])
            print("GEN :", full_generation.replace("\n", " ")[:300])

        pbar.update(1)
        pbar.set_postfix(
            acc=f"{correct / total:.4f}",
            failed=extract_failed,
            gold_miss=gold_lookup_miss,
        )

    pbar.close()

    acc = correct / total if total else 0.0
    result = {
        "model": tag,
        "target_n": target_samples,
        "eval_n": total,
        "seen_n": seen,
        "skipped_n": skipped,
        "extract_failed_n": extract_failed,
        "nonempty_generation_n": nonempty_generation_n,
        "avg_generated_tokens": round(total_generated_tokens / total, 4) if total else 0.0,
        "gold_lookup_miss_n": gold_lookup_miss,
        "gold_by_id_hit_n": gold_by_id_hit,
        "gold_by_question_hit_n": gold_by_question_hit,
        "correct": correct,
        "acc": acc,
        "reasoning_mode": args.reasoning_mode,
        "train_mode": args.train_mode if args.train_mode is not None else "original",
        "max_new_tokens_reasoning": max_new_tokens,
        "prompt_type": "chat-then-manual-boxed-prefix",
        "judge": "math_equal",
        "gold_source": "load_pairs_test_prefer_id",
    }

    print(result)

    os.makedirs("./out", exist_ok=True)
    out_jsonl = f"./out/{tag}.reasoning_answer_acc.jsonl"
    out_metrics = f"./out/{tag}.reasoning_answer_acc.metrics.json"

    with open(out_jsonl, "w", encoding="utf-8") as f:
        for row in save_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with open(out_metrics, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()