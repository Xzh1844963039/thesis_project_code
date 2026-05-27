import argparse
import json
import os
import re
from typing import Any, Dict, Iterable, List, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

try:
    from peft import PeftModel
except Exception:
    PeftModel = None


# -----------------------------
# robust boxed extraction + normalization
# -----------------------------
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


# -----------------------------
# prediction extraction (STRICT)
# -----------------------------
_NUM_OR_FRAC_PAT = re.compile(r"(-?\d+\s*/\s*\d+|-?\d+\.\d+|-?\d+)")
_LATEX_FRAC_PAT = re.compile(r"\\frac\s*\{[^{}]+\}\s*\{[^{}]+\}")


def _has_answer_like_token(s: str) -> bool:
    if not s:
        return False
    if _NUM_OR_FRAC_PAT.search(s.replace(",", "")):
        return True
    if _LATEX_FRAC_PAT.search(s):
        return True
    if _find_last_boxed_content(s) is not None:
        return True
    return False


def extract_pred_answer_strict(gen: str) -> str:
    """
    STRICT:
    1) find #### payload (allow no space: "####10")
    2) boxed/fbox
    3) last numeric token
    If none -> return "" (do NOT treat Chinese sentence as answer).
    """
    t = (gen or "").strip()
    if not t:
        return ""

    # #### payload: accept "#### 10" or "####10"
    m = re.search(r"####\s*([^\n\r]+)", t)
    if m:
        cand = m.group(1).strip()
        cand_norm = norm_math_answer(cand)
        return cand_norm if _has_answer_like_token(cand_norm) else ""

    boxed = _find_last_boxed_content(t)
    if boxed:
        cand_norm = norm_math_answer(boxed)
        return cand_norm if _has_answer_like_token(cand_norm) else ""

    tokens = _NUM_OR_FRAC_PAT.findall(t.replace(",", ""))
    if tokens:
        cand_norm = norm_math_answer(tokens[-1])
        return cand_norm if _has_answer_like_token(cand_norm) else ""

    return ""


# -----------------------------
# gapaware reader + reasoning join
# -----------------------------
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


# -----------------------------
# model loader (supports LoRA)
# -----------------------------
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


def build_chat_prompt(tok, question: str, reasoning_steps: List[str]) -> str:
    """
    IMPORTANT: use Qwen chat template, otherwise it will drift.
    Also enforce strict output format.
    """
    q = (question or "").strip()
    r = join_steps(reasoning_steps)

    messages = [
        {"role": "system", "content": "You are a helpful math solver. Follow formatting rules exactly."},
        {
            "role": "user",
            "content": (
                "You will be given a math problem and a worked solution (reasoning). "
                "Your task is to output ONLY the final answer.\n\n"
                "Output format MUST be exactly:\n"
                "#### <answer>\n\n"
                f"Problem:\n{q}\n\n"
                f"Reasoning:\n{r}\n"
            ),
        },
    ]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def eval_one_mode(
    rows: List[Dict[str, Any]],
    mode: str,  # base/final
    tok,
    model,
    *,
    max_new_tokens: int = 16,
    max_input_len: int = 1024,
    debug_n: int = 2,
) -> Dict[str, Any]:
    correct = 0
    total = 0

    for r in rows:
        q = (r.get("question") or "").strip()
        gold = norm_math_answer((r.get("gold_answer") or "").strip())
        if not q or not gold:
            continue

        steps = (((r.get(mode) or {}).get("steps")) or [])
        if not isinstance(steps, list) or not steps:
            continue

        prompt = build_chat_prompt(tok, q, steps)

        inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=max_input_len)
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
        pred = extract_pred_answer_strict(gen)

        total += 1
        if pred and pred == gold:
            correct += 1

        if total <= debug_n:
            print("-----")
            print("MODE:", mode)
            print("GOLD:", gold)
            print("GEN :", gen.replace("\n", " ")[:200])
            print("PRED:", pred)

    acc = correct / total if total else 0.0
    return {"mode": mode, "n": total, "correct": correct, "acc": acc}


def load_rows(gapaware_jsonl: str, max_samples: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for obj in iter_jsonl(gapaware_jsonl):
        rows.append(obj)
        if max_samples > 0 and len(rows) >= max_samples:
            break
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gapaware_jsonl", required=True)
    p.add_argument("--mode", choices=["base", "final", "both"], default="both")
    p.add_argument("--max_samples", type=int, default=20)
    p.add_argument("--debug_n", type=int, default=2)
    p.add_argument("--max_new_tokens", type=int, default=16)

    p.add_argument("--model_path", default=None)
    p.add_argument("--base_model_path", default=None)
    p.add_argument("--lora_dir", default=None)
    args = p.parse_args()

    rows = load_rows(args.gapaware_jsonl, max_samples=args.max_samples)
    tok, model = load_model_and_tokenizer(
        model_path=args.model_path,
        base_model_path=args.base_model_path,
        lora_dir=args.lora_dir,
    )

    results = []
    if args.mode in ("base", "both"):
        results.append(eval_one_mode(rows, "base", tok, model, max_new_tokens=args.max_new_tokens, debug_n=args.debug_n))
    if args.mode in ("final", "both"):
        results.append(eval_one_mode(rows, "final", tok, model, max_new_tokens=args.max_new_tokens, debug_n=args.debug_n))

    print({"gapaware_jsonl": args.gapaware_jsonl, "results": results})


if __name__ == "__main__":
    main()
