#gap_repro/fix_existing_cot_local_step_v16_fullsft_oriented_student_signal_api_fixed.py
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
v16: full-SFT-oriented local CoT repair with student signal and API-fixed teacher calls.

What changed vs v13_api_fixed
-----------------------------
1. Keep the working llm_api.call_llm(...) interface.
2. Strongly restrict low-value bridge_insert candidates.
3. Prefer step_split and local_clarification over bridge_insert.
4. Only accept bridge_insert if it adds a concrete mathematical relation,
   not generic teaching narration.
5. Keep debug output visible so we can inspect teacher call status.

This version is meant to be the next practical iteration after observing that
v13_api_fixed over-accepted many low-value bridge_insert patches.
"""

import argparse
import json
import os
import random
import re
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple

from llm_api import call_llm


ALLOWED_TYPES = {"keep", "bridge_insert", "step_split", "local_clarification"}
LOW_VALUE_BRIDGE_STARTS = [
    "we can",
    "next, we can",
    "next we can",
    "we note that",
    "this means",
    "to check",
    "calculating",
    "this step clarifies",
    "we now",
    "now we",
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

def normalize_text(s: str) -> str:
    s = (s or "").replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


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


def cheap_token_len(s: str) -> int:
    return len(re.findall(r"\S+|[\u4e00-\u9fff]", s or ""))


def split_steps(text: str) -> List[str]:
    text = normalize_text(text)
    if not text:
        return []
    lines = [x.strip() for x in text.split("\n") if x.strip()]
    if len(lines) >= 3:
        return lines
    parts = re.split(r"(?<=[\.。；;:：])\s+", text)
    parts = [p.strip() for p in parts if p.strip()]
    return parts if len(parts) >= 3 else [text]


def rejoin_steps(steps: List[str]) -> str:
    return "\n".join([x.strip() for x in steps if x.strip()]).strip()


def extract_boxed(text: str) -> str:
    m = re.findall(r"\\boxed\{([^{}]+)\}", text or "")
    return m[-1].strip() if m else ""


def answer_anchor(text: str) -> str:
    boxed = extract_boxed(text)
    if boxed:
        return boxed
    lines = [x.strip() for x in (text or "").splitlines() if x.strip()]
    return lines[-1][-64:] if lines else ""


def length_growth_ok(original: str, revised: str, max_ratio: float = 1.15) -> bool:
    o = max(1, cheap_token_len(original))
    r = cheap_token_len(revised)
    return r <= int(o * max_ratio) + 5


def anchor_overlap(a: str, b: str) -> float:
    sa = set(re.findall(r"\\[A-Za-z]+|-?\d+(?:\.\d+)?|[A-Za-z]\w*|[=+\-*/^_]", a or ""))
    sb = set(re.findall(r"\\[A-Za-z]+|-?\d+(?:\.\d+)?|[A-Za-z]\w*|[=+\-*/^_]", b or ""))
    if not sa:
        return 0.0
    return len(sa & sb) / max(1, len(sa))


def has_concrete_math_relation(text: str) -> bool:
    t = text or ""
    if re.search(r"=|\\frac|\\sqrt|\bmod\b|\bsin\b|\bcos\b|\btan\b|\bderivative\b|\bsection formula\b|\bchain rule\b", t, flags=re.I):
        return True
    if len(re.findall(r"-?\d+(?:\.\d+)?", t)) >= 1 and len(re.findall(r"[A-Za-z]", t)) >= 2:
        return True
    return False


def low_value_bridge(text: str) -> bool:
    low = normalize_text(text).lower()
    if any(low.startswith(x) for x in LOW_VALUE_BRIDGE_STARTS):
        if not has_concrete_math_relation(text):
            return True
    generic_patterns = [
        r"^this step clarifies",
        r"^next,? we can",
        r"^we can [a-z]",
        r"^we note that",
        r"^this means",
        r"^to check",
        r"^calculating .* gives",
    ]
    if any(re.search(p, low) for p in generic_patterns):
        if not has_concrete_math_relation(text):
            return True
    return False


def bridge_is_valid(inserted: str, target_step: str, next_step: str) -> Tuple[bool, str]:
    b = normalize_text(inserted)
    if not b:
        return False, "empty_bridge"
    if low_value_bridge(b):
        return False, "low_value_bridge"
    if cheap_token_len(b) < 6:
        return False, "bridge_too_short"
    if cheap_token_len(b) > 28:
        return False, "bridge_too_long"
    if not has_concrete_math_relation(b):
        return False, "bridge_lacks_concrete_relation"
    if max(anchor_overlap(target_step, b), anchor_overlap(next_step, b)) < 0.10:
        return False, "bridge_not_local_enough"
    return True, "ok"


def split_is_valid(s1: str, s2: str, target_step: str) -> Tuple[bool, str]:
    if not s1 or not s2:
        return False, "empty_split"
    if cheap_token_len(s1) < 4 or cheap_token_len(s2) < 4:
        return False, "split_too_short"
    if cheap_token_len(s1) > 40 or cheap_token_len(s2) > 40:
        return False, "split_too_long"
    if anchor_overlap(target_step, s1 + " " + s2) < 0.12:
        return False, "split_not_local_enough"
    return True, "ok"


def clarify_is_valid(c: str, target_step: str) -> Tuple[bool, str]:
    if not c:
        return False, "empty_clarification"
    if cheap_token_len(c) < 5:
        return False, "clarification_too_short"
    if cheap_token_len(c) > max(50, int(cheap_token_len(target_step) * 1.5)):
        return False, "clarification_too_long"
    if anchor_overlap(target_step, c) < 0.12:
        return False, "clarification_not_local_enough"
    return True, "ok"


# -----------------------------
# Student signal
# -----------------------------

def collect_student_signal(row: Dict[str, Any], steps: List[str]) -> Dict[str, Any]:
    signal = {"source": "heuristic", "step_scores": [], "hardest_idx": 0}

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

    scores = []
    for s in steps:
        token_len = cheap_token_len(s)
        symbol_bonus = 0.10 * len(re.findall(r"[=+\-*/^\\]", s))
        equation_bonus = 0.25 if "=" in s else 0.0
        scores.append(0.02 * token_len + symbol_bonus + equation_bonus)
    signal["step_scores"] = scores
    signal["hardest_idx"] = int(max(range(len(scores)), key=lambda i: scores[i])) if scores else 0
    return signal


def target_window(hardest_idx: int, n_steps: int) -> Tuple[int, int]:
    if n_steps <= 1:
        return 0, 0
    return max(0, hardest_idx - 1), min(n_steps - 1, hardest_idx + 1)


# -----------------------------
# Teacher call
# -----------------------------

def parse_json_obj(raw: str) -> Optional[Dict[str, Any]]:
    raw = normalize_text(raw)
    m = re.search(r"\{[\s\S]*\}", raw)
    if m:
        raw = m.group(0)
    try:
        return json.loads(raw)
    except Exception:
        return None


def teacher_call(prompt: str, model: str, temperature: float, top_p: float, max_tokens: int) -> Tuple[str, str]:
    try:
        raw = call_llm(
            prompt=prompt,
            model=model,
            temp=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            clean_md=False,
        )
        return normalize_text(raw), "ok"
    except Exception as e:
        return "", f"error:{repr(e)}"


def build_bridge_prompt(question: str, full_cot: str, local_block: str, hardest_idx: int, l: int, r: int) -> str:
    return f"""
You are editing a math chain-of-thought for a small student model under supervised fine-tuning.
Task type: bridge_insert.
Insert ONE short local bridge step inside the target local block.
The bridge must contain a concrete mathematical relation, variable link, or equation source.
Do NOT return generic narration like "Next, we can..." or "This means..." unless it also states the concrete relation.
Do not rewrite the whole solution. Do not change the final answer.
Return STRICT JSON with fields: inserted_step, brief_reason

Question:
{question}

Original full CoT:
{full_cot}

Hardest step index: {hardest_idx}
Target local window: [{l}, {r}]
Target local block:
{local_block}
""".strip()


def build_split_prompt(question: str, full_cot: str, target_step: str, hardest_idx: int) -> str:
    return f"""
You are editing a math chain-of-thought for a small student model under supervised fine-tuning.
Task type: step_split.
Split ONE oversized step into TWO shorter local steps.
Keep the same mathematical content and strategy.
Do not change the final answer.
Return STRICT JSON with fields: split_step_1, split_step_2, brief_reason

Question:
{question}

Original full CoT:
{full_cot}

Hardest step index: {hardest_idx}
Target step:
{target_step}
""".strip()


def build_clarify_prompt(question: str, full_cot: str, target_step: str, hardest_idx: int) -> str:
    return f"""
You are editing a math chain-of-thought for a small student model under supervised fine-tuning.
Task type: local_clarification.
Clarify ONE local variable/equation transition inside the target step.
Keep the step close to the original style. Avoid long explanations.
Do not change the final answer.
Return STRICT JSON with fields: clarified_step, brief_reason

Question:
{question}

Original full CoT:
{full_cot}

Hardest step index: {hardest_idx}
Target step:
{target_step}
""".strip()


# -----------------------------
# Candidate builders
# -----------------------------

def build_bridge_candidate(raw: str, steps: List[str], l: int, r: int) -> Tuple[Optional[Dict[str, Any]], str]:
    obj = parse_json_obj(raw)
    if not obj:
        return None, "parse_failed"
    inserted = normalize_text(str(obj.get("inserted_step", "")))
    reason = normalize_text(str(obj.get("brief_reason", "")))
    target_step = steps[min(r, len(steps) - 1)] if steps else ""
    next_step = steps[min(r + 1, len(steps) - 1)] if steps and r + 1 < len(steps) else target_step
    ok, why = bridge_is_valid(inserted, target_step, next_step)
    if not ok:
        return None, why
    insert_pos = min(r, len(steps) - 1)
    new_steps = steps[:insert_pos + 1] + [inserted] + steps[insert_pos + 1:]
    return {
        "candidate_type": "bridge_insert",
        "revised_full": rejoin_steps(new_steps),
        "brief_reason": reason,
        "raw": raw,
    }, "ok"


def build_split_candidate(raw: str, steps: List[str], target_idx: int) -> Tuple[Optional[Dict[str, Any]], str]:
    obj = parse_json_obj(raw)
    if not obj:
        return None, "parse_failed"
    s1 = normalize_text(str(obj.get("split_step_1", "")))
    s2 = normalize_text(str(obj.get("split_step_2", "")))
    reason = normalize_text(str(obj.get("brief_reason", "")))
    ok, why = split_is_valid(s1, s2, steps[target_idx])
    if not ok:
        return None, why
    new_steps = steps[:target_idx] + [s1, s2] + steps[target_idx + 1:]
    return {
        "candidate_type": "step_split",
        "revised_full": rejoin_steps(new_steps),
        "brief_reason": reason,
        "raw": raw,
    }, "ok"


def build_clarify_candidate(raw: str, steps: List[str], target_idx: int) -> Tuple[Optional[Dict[str, Any]], str]:
    obj = parse_json_obj(raw)
    if not obj:
        return None, "parse_failed"
    clarified = normalize_text(str(obj.get("clarified_step", "")))
    reason = normalize_text(str(obj.get("brief_reason", "")))
    ok, why = clarify_is_valid(clarified, steps[target_idx])
    if not ok:
        return None, why
    new_steps = steps[:]
    new_steps[target_idx] = clarified
    return {
        "candidate_type": "local_clarification",
        "revised_full": rejoin_steps(new_steps),
        "brief_reason": reason,
        "raw": raw,
    }, "ok"


# -----------------------------
# Selection
# -----------------------------

def hard_reject(original: str, revised: str) -> Tuple[bool, str]:
    if not revised.strip():
        return True, "empty_revised"
    if not length_growth_ok(original, revised, max_ratio=1.15):
        return True, "length_growth_too_large"
    oa = answer_anchor(original)
    ra = answer_anchor(revised)
    if oa and ra and oa != ra:
        return True, "answer_anchor_changed"
    return False, ""


def choose_candidate(original: str, candidates: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    accepted = []
    for cand in candidates:
        rej, reason = hard_reject(original, cand["revised_full"])
        if rej:
            cand["_reject_reason"] = reason
            continue
        accepted.append(cand)

    if not accepted:
        return (
            {"candidate_type": "keep", "revised_full": original, "brief_reason": "no_valid_patch_candidate", "raw": ""},
            {"reason": "all_rejected_or_empty", "score": 0.0},
        )

    # Prefer split / clarify first; bridge only if it survives stricter local validation.
    priority = {"step_split": 0, "local_clarification": 1, "bridge_insert": 2, "keep": 99}
    accepted.sort(key=lambda x: priority.get(x["candidate_type"], 99))
    best = accepted[0]
    return best, {"reason": "accepted_priority_valid_patch", "score": 1.0}


# -----------------------------
# Per-row processing
# -----------------------------

def process_one_row(row: Dict[str, Any], row_idx: int, model: str, temperature: float, top_p: float, max_tokens: int, verbose: bool = True) -> Dict[str, Any]:
    new_row = deepcopy(row)
    question = get_question(row)
    original = get_answer_text(row)

    if not question or not original:
        new_row["fix_debug"] = {
            "version": "v16_api_fixed_bridge_restricted",
            "changed": False,
            "reason": "missing_question_or_answer",
            "chosen_candidate_type": "keep",
        }
        return new_row

    steps = split_steps(original)
    signal = collect_student_signal(row, steps)
    hardest_idx = signal["hardest_idx"]
    l, r = target_window(hardest_idx, len(steps))
    local_block = rejoin_steps(steps[l:r + 1])
    target_idx = max(0, min(hardest_idx, len(steps) - 1)) if steps else 0
    target_step = steps[target_idx] if steps else ""

    call_debug = []
    build_debug = []
    candidates = []

    # bridge
    raw, status = teacher_call(build_bridge_prompt(question, original, local_block, hardest_idx, l, r), model, temperature, top_p, max_tokens)
    call_debug.append({"task": "bridge_insert", "status": status, "preview": raw[:160]})
    if status == "ok":
        cand, why = build_bridge_candidate(raw, steps, l, r)
        build_debug.append({"task": "bridge_insert", "build_status": why})
        if cand:
            candidates.append(cand)
    else:
        build_debug.append({"task": "bridge_insert", "build_status": status})

    # split
    if target_step:
        raw, status = teacher_call(build_split_prompt(question, original, target_step, hardest_idx), model, temperature, top_p, max_tokens)
        call_debug.append({"task": "step_split", "status": status, "preview": raw[:160]})
        if status == "ok":
            cand, why = build_split_candidate(raw, steps, target_idx)
            build_debug.append({"task": "step_split", "build_status": why})
            if cand:
                candidates.append(cand)
        else:
            build_debug.append({"task": "step_split", "build_status": status})

    # clarify
    if target_step:
        raw, status = teacher_call(build_clarify_prompt(question, original, target_step, hardest_idx), model, temperature, top_p, max_tokens)
        call_debug.append({"task": "local_clarification", "status": status, "preview": raw[:160]})
        if status == "ok":
            cand, why = build_clarify_candidate(raw, steps, target_idx)
            build_debug.append({"task": "local_clarification", "build_status": why})
            if cand:
                candidates.append(cand)
        else:
            build_debug.append({"task": "local_clarification", "build_status": status})

    best, best_diag = choose_candidate(original, candidates)
    changed = best["candidate_type"] != "keep" and normalize_text(best["revised_full"]) != normalize_text(original)

    if verbose:
        ok_calls = sum(1 for x in call_debug if x["status"] == "ok")
        print(f"row={row_idx} ok_calls={ok_calls} teacher_candidate_count={len(candidates)} chosen={best['candidate_type']}", flush=True)
        for x in call_debug:
            print(f"  task={x['task']} status={x['status']} preview={x['preview'][:120]}", flush=True)
        for x in build_debug:
            print(f"  build task={x['task']} build_status={x['build_status']}", flush=True)

    new_row["original_answer"] = original
    new_row["answer"] = best["revised_full"] if changed else original
    new_row["fix_debug"] = {
        "version": "v16_api_fixed_bridge_restricted",
        "changed": changed,
        "signal_source": signal.get("source", "heuristic"),
        "step_scores": signal.get("step_scores", []),
        "hardest_step_idx": hardest_idx,
        "target_window": [l, r],
        "teacher_call_debug": call_debug,
        "candidate_build_debug": build_debug,
        "teacher_candidate_count": len(candidates),
        "chosen_candidate_type": best.get("candidate_type", "keep"),
        "chosen_candidate_reason": best.get("brief_reason", ""),
        "candidate_score": best_diag.get("score", 0.0),
        "reason": best_diag.get("reason", "unknown"),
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
    parser.add_argument("--max_tokens", type=int, default=900)
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--flush_every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    rows = read_jsonl(args.input_jsonl, max_samples=args.max_samples)
    if os.path.exists(args.output_jsonl):
        os.remove(args.output_jsonl)

    print(f"loaded={len(rows)} done=0 todo={len(rows)} output={args.output_jsonl}", flush=True)

    out_rows = []
    done = 0
    for i, row in enumerate(rows):
        new_row = process_one_row(row, i, args.model, args.temperature, args.top_p, args.max_tokens, verbose=True)
        out_rows.append(new_row)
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
    ok_calls = 0
    total_calls = 0
    for r in final_rows:
        t = r.get("fix_debug", {}).get("chosen_candidate_type", "NA")
        type_stats[t] = type_stats.get(t, 0) + 1
        for x in r.get("fix_debug", {}).get("teacher_call_debug", []):
            total_calls += 1
            if x.get("status") == "ok":
                ok_calls += 1
    print(f"rows={len(final_rows)} changed={changed} types={type_stats} teacher_ok_calls={ok_calls}/{total_calls}", flush=True)


if __name__ == "__main__":
    main()
