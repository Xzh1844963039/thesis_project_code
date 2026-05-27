#gap_repro/fix_existing_cot_local_step_v15_template_constrained_student_signal.py
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
v15: template-constrained local CoT editor for full-SFT-oriented repair.

This version is written specifically to fix the repeated all-keep failures in v13/v14.

Core design changes
-------------------
1. DO NOT ask the teacher to freely choose an edit type.
   The controller enumerates 3 fixed edit tasks:
   - bridge_insert
   - step_split
   - local_clarification

2. DO NOT ask the teacher to rewrite the full CoT.
   The teacher only returns a local patch.

3. DO NOT rely on heavy acceptance scoring.
   We only apply lightweight hard checks + simple priority-based selection.

4. Student signal is used in a real controller role:
   - select hardest step / local window
   - decide where the patch is applied
   - bias acceptance toward the target hardest region

Goal
----
First restore a non-zero changed ratio under conservative local edits.
This script is designed for smoke tests first, not for final 5000-sample production.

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
Each row keeps original fields and updates/adds:
- original_answer
- answer
- fix_debug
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


ALLOWED_TYPES = {"keep", "bridge_insert", "step_split", "local_clarification"}
GENERIC_TEACHING_PHRASES = [
    "我们知道", "注意到", "因此可以看出", "接下来我们", "下面我们", "由此可得",
    "it is easy to see", "note that", "we know that", "therefore we can see", "next we", "thus we have",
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


def teaching_phrase_penalty(text: str) -> int:
    t = text.lower()
    return sum(1 for p in GENERIC_TEACHING_PHRASES if p.lower() in t)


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
    phrase_penalty = max(0, teaching_phrase_penalty(revised) - teaching_phrase_penalty(original))
    return abs(length_ratio - 1.0) + 0.05 * phrase_penalty


def local_patch_too_similar(patch: str, local_block: str) -> bool:
    a = set(normalize_text(patch))
    b = set(normalize_text(local_block))
    denom = max(1, len(a | b))
    overlap = len(a & b) / denom
    return overlap > 0.97


def length_growth_ok(original: str, revised: str, max_ratio: float = 1.20) -> bool:
    orig_len = max(1, cheap_token_len(original))
    rev_len = cheap_token_len(revised)
    return rev_len <= int(orig_len * max_ratio) + 5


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

    # heuristic fallback
    scores = []
    for s in steps:
        token_len = cheap_token_len(s)
        symbol_bonus = 0.08 * len(re.findall(r"[=+\-*/^\\]", s))
        equation_bonus = 0.25 if "=" in s else 0.0
        dense_bonus = 0.15 if re.search(r"\d|[a-zA-Z]", s) else 0.0
        connective_penalty = 0.18 if re.search(r"so|thus|therefore|因为|所以|因此|由此", s.lower()) else 0.0
        scores.append(0.02 * token_len + symbol_bonus + equation_bonus + dense_bonus - connective_penalty)

    signal["step_scores"] = scores
    signal["hardest_idx"] = int(max(range(len(scores)), key=lambda i: scores[i])) if scores else 0
    return signal


def target_window(hardest_idx: int, n_steps: int) -> Tuple[int, int]:
    if n_steps <= 1:
        return 0, 0
    return max(0, hardest_idx - 1), min(n_steps - 1, hardest_idx + 1)


# -----------------------------
# LLM wrapper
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


# -----------------------------
# Constrained edit prompts
# -----------------------------

def build_bridge_prompt(question: str, full_cot: str, local_block: str, hardest_idx: int, l: int, r: int) -> List[Dict[str, str]]:
    system = (
        "You are editing a math chain-of-thought for a small student model under supervised fine-tuning.\n"
        "Task type: bridge_insert.\n"
        "Insert ONE short bridge step inside the target local block.\n"
        "Do not rewrite the whole block. Do not change the final answer.\n"
        "Return STRICT JSON with fields: inserted_step, brief_reason"
    )
    user = (
        f"Question:\n{question}\n\n"
        f"Original full CoT:\n{full_cot}\n\n"
        f"Hardest step index: {hardest_idx}\n"
        f"Target local window: [{l}, {r}]\n"
        f"Target local block:\n{local_block}\n\n"
        "Insert one minimal bridge step that makes the transition easier to learn."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def build_split_prompt(question: str, full_cot: str, target_step: str, hardest_idx: int) -> List[Dict[str, str]]:
    system = (
        "You are editing a math chain-of-thought for a small student model under supervised fine-tuning.\n"
        "Task type: step_split.\n"
        "Split ONE oversized step into TWO shorter steps.\n"
        "Do not change the strategy or answer.\n"
        "Return STRICT JSON with fields: split_step_1, split_step_2, brief_reason"
    )
    user = (
        f"Question:\n{question}\n\n"
        f"Original full CoT:\n{full_cot}\n\n"
        f"Hardest step index: {hardest_idx}\n"
        f"Target step:\n{target_step}\n\n"
        "Split this step into exactly two short steps with minimal wording changes."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def build_clarify_prompt(question: str, full_cot: str, target_step: str, hardest_idx: int) -> List[Dict[str, str]]:
    system = (
        "You are editing a math chain-of-thought for a small student model under supervised fine-tuning.\n"
        "Task type: local_clarification.\n"
        "Clarify ONE local variable/equation transition inside the target step.\n"
        "Keep the step close to the original style. Do not add long explanations.\n"
        "Return STRICT JSON with fields: clarified_step, brief_reason"
    )
    user = (
        f"Question:\n{question}\n\n"
        f"Original full CoT:\n{full_cot}\n\n"
        f"Hardest step index: {hardest_idx}\n"
        f"Target step:\n{target_step}\n\n"
        "Clarify only the local transition that is most likely to block a small student model."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_json_object(raw: str) -> Optional[Dict[str, Any]]:
    raw = strip_markdown_fence(raw)
    try:
        return json.loads(raw)
    except Exception:
        m = re.search(r"\{.*\}", raw, flags=re.S)
        if not m:
            return None
        try:
            return json.loads(m.group(0))
        except Exception:
            return None


# -----------------------------
# Patch builders
# -----------------------------

def build_bridge_candidate(raw: str, steps: List[str], l: int, r: int, local_block: str) -> Optional[Dict[str, Any]]:
    obj = parse_json_object(raw)
    if not obj:
        return None
    inserted = normalize_text(str(obj.get("inserted_step", "")))
    reason = normalize_text(str(obj.get("brief_reason", "")))
    if not inserted:
        return None
    if local_patch_too_similar(inserted, local_block):
        return None
    # insert between l and r if possible; simplest safe policy = append after hardest-local first step
    new_steps = steps[:]
    insert_pos = min(r, len(new_steps) - 1)
    new_steps = new_steps[:insert_pos + 1] + [inserted] + new_steps[insert_pos + 1:]
    return {
        "candidate_type": "bridge_insert",
        "revised_full": rejoin_steps(new_steps),
        "brief_reason": reason,
        "raw": raw,
    }


def build_split_candidate(raw: str, steps: List[str], target_idx: int, local_block: str) -> Optional[Dict[str, Any]]:
    obj = parse_json_object(raw)
    if not obj:
        return None
    s1 = normalize_text(str(obj.get("split_step_1", "")))
    s2 = normalize_text(str(obj.get("split_step_2", "")))
    reason = normalize_text(str(obj.get("brief_reason", "")))
    if not s1 or not s2:
        return None
    merged = s1 + " " + s2
    if local_patch_too_similar(merged, steps[target_idx]):
        return None
    new_steps = steps[:target_idx] + [s1, s2] + steps[target_idx + 1:]
    return {
        "candidate_type": "step_split",
        "revised_full": rejoin_steps(new_steps),
        "brief_reason": reason,
        "raw": raw,
    }


def build_clarify_candidate(raw: str, steps: List[str], target_idx: int) -> Optional[Dict[str, Any]]:
    obj = parse_json_object(raw)
    if not obj:
        return None
    clarified = normalize_text(str(obj.get("clarified_step", "")))
    reason = normalize_text(str(obj.get("brief_reason", "")))
    if not clarified:
        return None
    if local_patch_too_similar(clarified, steps[target_idx]):
        return None
    new_steps = steps[:]
    new_steps[target_idx] = clarified
    return {
        "candidate_type": "local_clarification",
        "revised_full": rejoin_steps(new_steps),
        "brief_reason": reason,
        "raw": raw,
    }


# -----------------------------
# Validation + selection
# -----------------------------

def hard_reject(original: str, revised: str) -> Tuple[bool, str]:
    if not revised.strip():
        return True, "empty_revised"
    if not length_growth_ok(original, revised, max_ratio=1.20):
        return True, "length_growth_too_large"
    oa = answer_anchor(original)
    ra = answer_anchor(revised)
    if oa and ra and oa != ra:
        return True, "answer_anchor_changed"
    return False, ""


def soft_score(original: str, revised: str, ctype: str, hardest_idx: int, target_idx: int, l: int, r: int) -> float:
    type_bonus = {"bridge_insert": 0.35, "step_split": 0.31, "local_clarification": 0.24, "keep": 0.0}[ctype]
    align_bonus = 0.18 if target_idx == hardest_idx else (0.10 if l <= target_idx <= r else 0.0)
    drift_penalty = 0.30 * style_shift_score(original, revised)
    teach_penalty = 0.06 * max(0, teaching_phrase_penalty(revised) - teaching_phrase_penalty(original))
    return type_bonus + align_bonus - drift_penalty - teach_penalty


def choose_candidate(original: str, hardest_idx: int, l: int, r: int, candidates: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    accepted = []
    for cand in candidates:
        rej, reason = hard_reject(original, cand["revised_full"])
        if rej:
            cand["_reject_reason"] = reason
            continue
        score = soft_score(
            original=original,
            revised=cand["revised_full"],
            ctype=cand["candidate_type"],
            hardest_idx=hardest_idx,
            target_idx=cand.get("target_idx", hardest_idx),
            l=l,
            r=r,
        )
        cand["_score"] = score
        accepted.append(cand)

    if not accepted:
        return (
            {"candidate_type": "keep", "revised_full": original, "brief_reason": "no_valid_patch_candidate", "raw": ""},
            {"score": 0.0, "reason": "all_rejected_or_empty"},
        )

    # strong priority order to avoid collapsing to keep
    priority = {"bridge_insert": 0, "step_split": 1, "local_clarification": 2, "keep": 99}
    accepted.sort(key=lambda x: (-x["_score"], priority.get(x["candidate_type"], 99)))
    best = accepted[0]

    # relaxed acceptance: if valid and score is not terrible, accept
    if best["candidate_type"] != "keep" and best["_score"] >= 0.02:
        return best, {"score": best["_score"], "reason": "accepted_valid_patch"}

    return (
        {"candidate_type": "keep", "revised_full": original, "brief_reason": "score_too_low_keep", "raw": ""},
        {"score": 0.0, "reason": "valid_but_low_score"},
    )


# -----------------------------
# Per-row pipeline
# -----------------------------

def process_one_row(row: Dict[str, Any], model: str, fallback_model: str, temperature: float, top_p: float, max_tokens: int) -> Dict[str, Any]:
    new_row = deepcopy(row)
    question = get_question(row)
    original = get_answer_text(row)

    if not question or not original:
        new_row["fix_debug"] = {
            "version": "v15_template_constrained_student_signal",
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

    tried_models = [m for m in [model, fallback_model] if m]
    candidates: List[Dict[str, Any]] = []

    # A. bridge_insert on local block
    for m in tried_models:
        try:
            raw = call_llm(m, build_bridge_prompt(question, original, local_block, hardest_idx, l, r), temperature, top_p, max_tokens)
            cand = build_bridge_candidate(raw, steps, l, r, local_block)
            if cand:
                cand["_model"] = m
                cand["target_idx"] = hardest_idx
                candidates.append(cand)
                break
        except Exception:
            pass

    # B. step_split on hardest step
    target_idx = max(0, min(hardest_idx, len(steps) - 1)) if steps else 0
    target_step = steps[target_idx] if steps else ""
    if target_step:
        for m in tried_models:
            try:
                raw = call_llm(m, build_split_prompt(question, original, target_step, hardest_idx), temperature, top_p, max_tokens)
                cand = build_split_candidate(raw, steps, target_idx, target_step)
                if cand:
                    cand["_model"] = m
                    cand["target_idx"] = target_idx
                    candidates.append(cand)
                    break
            except Exception:
                pass

    # C. local_clarification on hardest step
    if target_step:
        for m in tried_models:
            try:
                raw = call_llm(m, build_clarify_prompt(question, original, target_step, hardest_idx), temperature, top_p, max_tokens)
                cand = build_clarify_candidate(raw, steps, target_idx)
                if cand:
                    cand["_model"] = m
                    cand["target_idx"] = target_idx
                    candidates.append(cand)
                    break
            except Exception:
                pass

    best, best_diag = choose_candidate(original, hardest_idx, l, r, candidates)
    changed = best["candidate_type"] != "keep" and normalize_text(best["revised_full"]) != normalize_text(original)

    new_row["original_answer"] = original
    new_row["answer"] = best["revised_full"] if changed else original
    new_row["fix_debug"] = {
        "version": "v15_template_constrained_student_signal",
        "changed": changed,
        "signal_source": signal.get("source", "heuristic"),
        "step_scores": signal.get("step_scores", []),
        "hardest_step_idx": hardest_idx,
        "target_window": [l, r],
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
