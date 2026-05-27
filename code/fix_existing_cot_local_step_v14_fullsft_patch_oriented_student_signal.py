#gap_repro/fix_existing_cot_local_step_v14_fullsft_patch_oriented_student_signal.py
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
v14: full-SFT-oriented local CoT repair with student-signal participation
and PATCH-BASED acceptance instead of whole-solution rewrite acceptance.

Why v14 exists
---------------
v13 failed because the system was too conservative:
- teacher generated a full revised CoT
- controller then applied many hard gates
- result: all samples became keep

v14 changes the pipeline:
1. student signal chooses the hardest local window
2. teacher ONLY proposes a local patch, not a full rewritten solution
3. controller stitches the patch back into the original CoT
4. acceptance is relaxed: only truly bad candidates are hard-rejected
5. student alignment explicitly participates in the score

Allowed candidate types
-----------------------
- keep
- bridge_insert
- step_split
- local_clarification

Expected input JSONL fields
---------------------------
Required:
- question OR problem
- answer OR solution OR cot

Optional student-signal fields:
- step_signals
- step_scores
- hardest_step_idx
- fix_debug.hardest_step_idx

Output JSONL
------------
Each row will contain:
- original_answer
- answer (possibly revised)
- fix_debug

Notes
-----
- This script assumes llm_api.chat_completion(...) exists in your project.
- Adjust the import path if needed.
"""

import argparse
import json
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple

try:
    from llm_api import chat_completion
except Exception:
    chat_completion = None


ALLOWED_TYPES = {
    "keep",
    "bridge_insert",
    "step_split",
    "local_clarification",
}

GENERIC_TEACHING_PHRASES = [
    "我们知道",
    "注意到",
    "因此可以看出",
    "接下来我们",
    "下面我们",
    "由此可得",
    "it is easy to see",
    "note that",
    "we know that",
    "therefore we can see",
    "next we",
    "thus we have",
]


# -----------------------------
# IO
# -----------------------------

def read_jsonl(path: str, max_samples: int = -1) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if max_samples > 0 and len(rows) >= max_samples:
                break
    return rows


def append_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# -----------------------------
# Basic helpers
# -----------------------------

def get_question(row: Dict[str, Any]) -> str:
    for k in ["question", "problem", "prompt", "instruction", "input"]:
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def get_answer_text(row: Dict[str, Any]) -> str:
    for k in ["answer", "solution", "cot", "response", "output"]:
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def normalize_text(s: str) -> str:
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def strip_markdown_fence(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_\-]*\n", "", s)
        s = re.sub(r"\n```$", "", s)
    return s.strip()


def cheap_token_len(s: str) -> int:
    if not s:
        return 0
    return len(re.findall(r"\S+|[\u4e00-\u9fff]", s))


def teaching_phrase_penalty(text: str) -> int:
    t = text.lower()
    penalty = 0
    for p in GENERIC_TEACHING_PHRASES:
        if p.lower() in t:
            penalty += 1
    return penalty


def contains_boxed(text: str) -> bool:
    return "\\boxed" in text or "boxed{" in text


def extract_boxed(text: str) -> str:
    m = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if m:
        return m[-1].strip()
    m2 = re.findall(r"boxed\{([^{}]+)\}", text)
    if m2:
        return m2[-1].strip()
    return ""


def answer_anchor(text: str) -> str:
    boxed = extract_boxed(text)
    if boxed:
        return boxed
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    if not lines:
        return ""
    return lines[-1][-64:]


def split_steps(text: str) -> List[str]:
    text = normalize_text(text)
    if not text:
        return []

    lines = [x.strip() for x in text.split("\n") if x.strip()]
    if len(lines) >= 3:
        return lines

    parts = re.split(r"(?<=[\.。；;:：])\s+", text)
    parts = [p.strip() for p in parts if p.strip()]
    if len(parts) >= 3:
        return parts

    return [text]


def rejoin_steps(steps: List[str]) -> str:
    return "\n".join([s.strip() for s in steps if s.strip()]).strip()


def style_shift_score(original: str, revised: str) -> float:
    orig_len = max(1, cheap_token_len(original))
    rev_len = max(1, cheap_token_len(revised))
    length_ratio = rev_len / orig_len
    phrase_penalty = teaching_phrase_penalty(revised) - teaching_phrase_penalty(original)
    return abs(length_ratio - 1.0) + 0.06 * max(0, phrase_penalty)


def length_growth_ok(original: str, revised: str, max_ratio: float = 1.25) -> bool:
    orig_len = max(1, cheap_token_len(original))
    rev_len = cheap_token_len(revised)
    return rev_len <= int(orig_len * max_ratio) + 5


def overlap_ratio(a: str, b: str) -> float:
    sa = set(a)
    sb = set(b)
    denom = max(1, len(sa | sb))
    return len(sa & sb) / denom


# -----------------------------
# Student signal
# -----------------------------

def collect_student_signal(row: Dict[str, Any], steps: List[str]) -> Dict[str, Any]:
    signal = {
        "source": "heuristic",
        "step_scores": [],
        "hardest_idx": 0,
    }

    for key in ["step_signals", "step_scores"]:
        val = row.get(key)
        if isinstance(val, list) and len(val) > 0:
            scores = []
            for x in val:
                if isinstance(x, dict):
                    sc = x.get("score", x.get("difficulty", x.get("value", 0.0)))
                else:
                    sc = x
                try:
                    scores.append(float(sc))
                except Exception:
                    scores.append(0.0)
            if len(scores) < len(steps):
                scores += [0.0] * (len(steps) - len(scores))
            scores = scores[:len(steps)]
            signal["source"] = key
            signal["step_scores"] = scores
            signal["hardest_idx"] = int(max(range(len(scores)), key=lambda i: scores[i])) if scores else 0
            return signal

    fd = row.get("fix_debug", {})
    if isinstance(fd, dict) and isinstance(fd.get("hardest_step_idx"), int):
        idx = int(fd["hardest_step_idx"])
        idx = max(0, min(idx, max(0, len(steps) - 1)))
        scores = [0.0] * len(steps)
        if steps:
            scores[idx] = 1.0
        signal["source"] = "fix_debug.hardest_step_idx"
        signal["step_scores"] = scores
        signal["hardest_idx"] = idx
        return signal

    if isinstance(row.get("hardest_step_idx"), int):
        idx = int(row["hardest_step_idx"])
        idx = max(0, min(idx, max(0, len(steps) - 1)))
        scores = [0.0] * len(steps)
        if steps:
            scores[idx] = 1.0
        signal["source"] = "hardest_step_idx"
        signal["step_scores"] = scores
        signal["hardest_idx"] = idx
        return signal

    scores = []
    for s in steps:
        token_len = cheap_token_len(s)
        symbol_bonus = len(re.findall(r"[=+\-*/^\\]", s)) * 0.10
        dense_formula_bonus = 0.25 if re.search(r"\d|[a-zA-Z]", s) and "=" in s else 0.0
        connective_penalty = 0.20 if re.search(r"so|thus|therefore|因为|所以|因此|由此", s.lower()) else 0.0
        score = 0.02 * token_len + symbol_bonus + dense_formula_bonus - connective_penalty
        scores.append(score)

    signal["step_scores"] = scores
    signal["hardest_idx"] = int(max(range(len(scores)), key=lambda i: scores[i])) if scores else 0
    return signal


def target_window(hardest_idx: int, n_steps: int) -> Tuple[int, int]:
    if n_steps <= 1:
        return 0, 0
    l = max(0, hardest_idx - 1)
    r = min(n_steps - 1, hardest_idx + 1)
    return l, r


# -----------------------------
# LLM
# -----------------------------

def call_llm(model: str, messages: List[Dict[str, str]], temperature: float, top_p: float, max_tokens: int) -> str:
    if chat_completion is None:
        raise RuntimeError("chat_completion is not available. Please fix llm_api import.")
    resp = chat_completion(
        model=model,
        messages=messages,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
    )
    if isinstance(resp, dict):
        try:
            return resp["choices"][0]["message"]["content"]
        except Exception:
            return str(resp)
    return str(resp)


def build_v14_prompt(question: str, full_cot: str, steps: List[str], signal: Dict[str, Any], l: int, r: int) -> List[Dict[str, str]]:
    target_steps = steps[l:r + 1]
    target_block = "\n".join([f"[{i+l}] {s}" for i, s in enumerate(target_steps)])
    step_scores = signal.get("step_scores", [])
    hardest_idx = signal.get("hardest_idx", 0)

    system = (
        "You are repairing a teacher-generated math chain-of-thought so that it becomes more learnable "
        "for a small student model under supervised fine-tuning.\n\n"
        "Do NOT rewrite the whole solution.\n"
        "Return only a LOCAL PATCH for the target local block.\n\n"
        "Allowed candidate types:\n"
        "- keep\n"
        "- bridge_insert\n"
        "- step_split\n"
        "- local_clarification\n\n"
        "Hard constraints:\n"
        "- Preserve the original solving strategy.\n"
        "- Preserve the final answer.\n"
        "- Edit only the target local block.\n"
        "- Avoid long pedagogical explanations.\n"
        "- Keep style close to the original math solution.\n"
        "- Make the following steps easier for a small student model to imitate.\n\n"
        "Return STRICT JSON with fields:\n"
        "candidate_type, revised_local_block, brief_reason"
    )

    user = (
        f"Question:\n{question}\n\n"
        f"Original full CoT:\n{full_cot}\n\n"
        f"Step scores from student signal / proxy:\n{step_scores}\n"
        f"Hardest step index: {hardest_idx}\n"
        f"Target local window: [{l}, {r}]\n\n"
        f"Target local block:\n{target_block}\n\n"
        "Task:\n"
        "Return a local patch only. If no safe local patch is useful, return keep."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_candidate(raw: str) -> Optional[Dict[str, Any]]:
    raw = strip_markdown_fence(raw)
    try:
        obj = json.loads(raw)
    except Exception:
        m = re.search(r"\{.*\}", raw, flags=re.S)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
        except Exception:
            return None

    ctype = str(obj.get("candidate_type", "keep")).strip()
    revised_local = normalize_text(str(obj.get("revised_local_block", "")))
    reason = normalize_text(str(obj.get("brief_reason", "")))

    if ctype not in ALLOWED_TYPES:
        return None
    if ctype != "keep" and not revised_local:
        return None

    return {
        "candidate_type": ctype,
        "revised_local_block": revised_local,
        "brief_reason": reason,
        "raw": raw,
    }


# -----------------------------
# Patch stitching
# -----------------------------

def apply_patch(steps: List[str], l: int, r: int, revised_local_block: str) -> str:
    local_steps = split_steps(revised_local_block)
    if not local_steps:
        return rejoin_steps(steps)
    new_steps = steps[:l] + local_steps + steps[r + 1:]
    return rejoin_steps(new_steps)


# -----------------------------
# Candidate scoring
# -----------------------------

def score_candidate(original: str, revised: str, ctype: str, signal: Dict[str, Any], l: int, r: int) -> Tuple[float, Dict[str, Any]]:
    diagnostics = {
        "type": ctype,
        "length_ok": True,
        "boxed_preserved": True,
        "style_shift": 0.0,
        "student_alignment_bonus": 0.0,
        "teaching_penalty": 0,
        "score": -999.0,
        "reject_reason": "",
    }

    if ctype == "keep":
        diagnostics["score"] = 0.0
        return 0.0, diagnostics

    if not revised.strip():
        diagnostics["reject_reason"] = "empty_revised"
        return -999.0, diagnostics

    if not length_growth_ok(original, revised, max_ratio=1.25):
        diagnostics["length_ok"] = False
        diagnostics["reject_reason"] = "length_growth_too_large"
        return -999.0, diagnostics

    orig_anchor = answer_anchor(original)
    rev_anchor = answer_anchor(revised)
    if orig_anchor and rev_anchor and orig_anchor != rev_anchor:
        diagnostics["boxed_preserved"] = False
        diagnostics["reject_reason"] = "answer_anchor_changed"
        return -999.0, diagnostics

    style_shift = style_shift_score(original, revised)
    teach_pen = max(0, teaching_phrase_penalty(revised) - teaching_phrase_penalty(original))

    hardest_idx = signal.get("hardest_idx", 0)
    align_bonus = 0.20 if l <= hardest_idx <= r else 0.0

    type_bonus = {
        "bridge_insert": 0.35,
        "step_split": 0.32,
        "local_clarification": 0.26,
        "keep": 0.0,
    }[ctype]

    score = type_bonus + align_bonus
    score -= 0.35 * style_shift
    score -= 0.08 * teach_pen

    if contains_boxed(original) and contains_boxed(revised):
        score += 0.04

    diagnostics["style_shift"] = style_shift
    diagnostics["student_alignment_bonus"] = align_bonus
    diagnostics["teaching_penalty"] = teach_pen
    diagnostics["score"] = score
    return score, diagnostics


def choose_best_candidate(original: str, steps: List[str], signal: Dict[str, Any], l: int, r: int, candidates: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any], str]:
    keep_diag = {"score": 0.0, "type": "keep", "reason": "default_keep"}
    best_c = {
        "candidate_type": "keep",
        "revised_local_block": "",
        "brief_reason": "no_valid_candidate",
        "raw": "",
    }
    best_diag = keep_diag
    best_full = original

    for cand in candidates:
        ctype = cand["candidate_type"]
        revised_full = original if ctype == "keep" else apply_patch(steps, l, r, cand["revised_local_block"])
        score, diag = score_candidate(original, revised_full, ctype, signal, l, r)
        diag = deepcopy(diag)
        diag["candidate_type"] = ctype
        cand["__full_revised__"] = revised_full
        cand["__score__"] = score
        cand["__diag__"] = diag

    valid = [c for c in candidates if c.get("__score__", -999) > -900]
    if not valid:
        return best_c, best_diag, best_full

    valid.sort(key=lambda c: c["__score__"], reverse=True)
    top = valid[0]

    # relaxed acceptance: better than keep by a little -> accept
    if top["candidate_type"] != "keep" and top["__score__"] >= 0.10:
        return top, top["__diag__"], top["__full_revised__"]

    return best_c, best_diag, best_full


# -----------------------------
# Row processing
# -----------------------------

def process_one_row(row: Dict[str, Any], model: str, fallback_model: str, temperature: float, top_p: float, max_tokens: int) -> Dict[str, Any]:
    new_row = deepcopy(row)
    question = get_question(row)
    original = get_answer_text(row)

    if not question or not original:
        new_row.setdefault("fix_debug", {})
        new_row["fix_debug"].update({
            "changed": False,
            "reason": "missing_question_or_answer",
            "chosen_candidate_type": "keep",
        })
        return new_row

    steps = split_steps(original)
    signal = collect_student_signal(row, steps)
    hardest_idx = signal["hardest_idx"]
    l, r = target_window(hardest_idx, len(steps))

    prompt = build_v14_prompt(question, original, steps, signal, l, r)
    candidates: List[Dict[str, Any]] = []
    tried_models = [m for m in [model, fallback_model] if m]

    for m in tried_models:
        try:
            raw = call_llm(m, prompt, temperature, top_p, max_tokens)
            cand = parse_candidate(raw)
            if cand is not None:
                cand["_model"] = m
                candidates.append(cand)
        except Exception as e:
            candidates.append({
                "candidate_type": "keep",
                "revised_local_block": "",
                "brief_reason": f"llm_error:{repr(e)}",
                "raw": "",
                "_model": m,
            })

    best, best_diag, best_full = choose_best_candidate(original, steps, signal, l, r, candidates)
    changed = best.get("candidate_type") != "keep" and normalize_text(best_full) != normalize_text(original)

    new_row["original_answer"] = original
    new_row["answer"] = best_full if changed else original
    new_row["fix_debug"] = {
        "version": "v14_fullsft_patch_oriented_student_signal",
        "changed": changed,
        "signal_source": signal.get("source", "heuristic"),
        "step_scores": signal.get("step_scores", []),
        "hardest_step_idx": hardest_idx,
        "target_window": [l, r],
        "chosen_candidate_type": best.get("candidate_type", "keep"),
        "chosen_candidate_reason": best.get("brief_reason", ""),
        "candidate_score": best_diag.get("score", 0.0),
        "candidate_diagnostics": best_diag,
        "num_candidates": len(candidates),
        "reason": "best_patch_candidate" if changed else "no_valid_patch_candidate",
    }
    return new_row


# -----------------------------
# Main
# -----------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_jsonl", type=str, required=True)
    parser.add_argument("--output_jsonl", type=str, required=True)
    parser.add_argument("--max_samples", type=int, default=-1)
    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--fallback_model", type=str, default="")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_tokens", type=int, default=1200)
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--flush_every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    rows = read_jsonl(args.input_jsonl, max_samples=args.max_samples)

    done = 0
    out_rows: List[Dict[str, Any]] = []
    print(f"loaded={len(rows)} done=0 todo={len(rows)} output={args.output_jsonl}", flush=True)

    if os.path.exists(args.output_jsonl):
        os.remove(args.output_jsonl)

    if args.num_workers <= 1:
        for row in rows:
            new_row = process_one_row(row, args.model, args.fallback_model, args.temperature, args.top_p, args.max_tokens)
            out_rows.append(new_row)
            done += 1
            if len(out_rows) >= args.flush_every:
                append_jsonl(args.output_jsonl, out_rows)
                out_rows = []
                print(f"progress={done}/{len(rows)}", flush=True)
    else:
        with ThreadPoolExecutor(max_workers=args.num_workers) as ex:
            futures = [
                ex.submit(process_one_row, row, args.model, args.fallback_model, args.temperature, args.top_p, args.max_tokens)
                for row in rows
            ]
            for fut in as_completed(futures):
                out_rows.append(fut.result())
                done += 1
                if len(out_rows) >= args.flush_every:
                    append_jsonl(args.output_jsonl, out_rows)
                    out_rows = []
                    print(f"progress={done}/{len(rows)}", flush=True)

    if out_rows:
        append_jsonl(args.output_jsonl, out_rows)

    final_rows = read_jsonl(args.output_jsonl)
    changed = sum(1 for r in final_rows if r.get("fix_debug", {}).get("changed"))
    type_stats: Dict[str, int] = {}
    for r in final_rows:
        t = r.get("fix_debug", {}).get("chosen_candidate_type", "NA")
        type_stats[t] = type_stats.get(t, 0) + 1
    print(f"rows={len(final_rows)} changed={changed} types={type_stats}", flush=True)


if __name__ == "__main__":
    main()
