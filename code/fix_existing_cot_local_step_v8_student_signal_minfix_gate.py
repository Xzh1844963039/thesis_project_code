# gap_repro/fix_existing_cot_local_step_v8_student_signal_minfix_gate.py

import argparse
import json
import math
import os
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Any, Tuple, Optional

from tqdm import tqdm

# make sure local llm_api.py can be imported
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from llm_api import call_llm
from src.student_scorer import StudentScorer, StudentCfg
from src.step_metrics import analyze_steps_with_student


SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."

STUDENT = None
STUDENT_LOCK = threading.Lock()

CAND_TYPES = ["step_split", "bridge_insert", "local_simplify", "var_clarify"]

TYPE_BONUS = {
    "step_split": 0.34,
    "bridge_insert": 0.24,
    "local_simplify": 0.25,
    "var_clarify": 0.28,
}


# ============================================================
# IO
# ============================================================
def load_jsonl(path: str, max_samples: int = -1) -> List[Dict]:
    rows = []
    if not os.path.exists(path):
        return rows

    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_samples > 0 and i >= max_samples:
                break
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def read_done_ids(path: str) -> set:
    done = set()
    if not os.path.exists(path):
        return done

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                sid = str(obj.get("sample_id", "")).strip()
                if sid:
                    done.add(sid)
            except Exception:
                continue
    return done


def append_jsonl(path: str, rows: List[Dict]) -> None:
    if not rows:
        return

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


# ============================================================
# Text utils
# ============================================================
def normalize_text(s: str) -> str:
    s = (s or "").replace("\r", "\n").strip()
    s = re.sub(r"\n{3,}", "\n\n", s)
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()


def extract_existing_cot(item: Dict) -> str:
    ans = str(item.get("answer", "") or "").strip()
    if ans:
        return normalize_text(ans)

    txt = str(item.get("text", "") or "")
    marker = "<|im_start|>assistant"
    if marker in txt:
        pos = txt.find(marker)
        tail = txt[pos + len(marker):].strip()
        if tail.startswith("Answer:"):
            tail = tail[len("Answer:"):].strip()
        return normalize_text(tail)

    return ""


def split_steps(text: str) -> List[str]:
    text = normalize_text(text)
    if not text:
        return []

    # Prefer line-level split if enough lines exist.
    lines = [x.strip() for x in text.split("\n") if x.strip()]
    if len(lines) >= 4:
        return lines

    # Split on explicit step / numbered markers.
    parts = re.split(r"(?=(?:^|\s)(?:Step\s*\d+[:.]|\d+[.)]))", text)
    parts = [x.strip() for x in parts if x.strip()]
    if len(parts) >= 4:
        return parts

    # Sentence fallback.
    sents = re.split(r"(?<=[\.\!\?。])\s+", text)
    sents = [x.strip() for x in sents if x.strip()]
    return sents if sents else [text]


def join_steps(steps: List[str]) -> str:
    return "\n".join([normalize_text(str(x)) for x in steps if normalize_text(str(x))]).strip()


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text or ""))


def has_boxed(text: str) -> bool:
    return bool(re.search(r"\\boxed\s*\{", text or ""))


def extract_last_boxed(text: str) -> str:
    if not text:
        return ""
    ms = re.findall(r"\\boxed\s*\{([\s\S]*?)\}", text)
    return ms[-1].strip() if ms else ""


def is_final_answer_step(step: str) -> bool:
    low = (step or "").lower()
    if has_boxed(step):
        return True
    cues = [
        "final answer",
        "the answer is",
        "thus the answer",
        "therefore the answer",
        "hence the answer",
        "so the answer",
    ]
    return any(x in low for x in cues)


def count_math_anchors(text: str) -> int:
    if not text:
        return 0
    score = 0
    score += len(re.findall(r"\\[A-Za-z]+", text))
    score += len(re.findall(r"-?\d+(?:\.\d+)?", text))
    score += text.count("=")
    score += len(re.findall(r"\b[a-zA-Z]\b", text))
    return score


def extract_anchor_tokens(text: str) -> List[str]:
    if not text:
        return []
    toks = []
    toks += re.findall(r"\\[A-Za-z]+", text)
    toks += re.findall(r"-?\d+(?:\.\d+)?", text)
    toks += re.findall(r"\b[a-zA-Z]\b", text)
    if "=" in text:
        toks.append("=")
    return toks


def local_anchor_overlap(source: str, cand: str) -> float:
    src = set(extract_anchor_tokens(source))
    out = set(extract_anchor_tokens(cand))
    if not src:
        return 1.0
    return len(src & out) / max(1, len(src))


def anchor_recall_count(source: str, cand: str) -> float:
    src = extract_anchor_tokens(source)
    out = extract_anchor_tokens(cand)
    if not src:
        return 1.0
    src_counter = Counter(src)
    out_counter = Counter(out)

    hit = 0
    total = 0
    for k, v in src_counter.items():
        total += v
        hit += min(v, out_counter.get(k, 0))
    return hit / max(1, total)


def clip_words(text: str, max_words: int) -> str:
    text = normalize_text(text)
    ws = re.findall(r"\S+", text)
    if len(ws) <= max_words:
        return text
    return " ".join(ws[:max_words]).strip()


def strip_step_prefix(s: str) -> str:
    s = normalize_text(s)
    s = re.sub(r"^[-*\s]*Step\s*\d+\s*[:.)]\s*", "", s, flags=re.I)
    s = re.sub(r"^[-*\s]*\d+\s*[:.)]\s*", "", s)
    return s.strip()


def get_proxy_answer(item: Dict, existing_cot: str) -> str:
    for key in ["gold_answer", "final_answer"]:
        v = str(item.get(key, "") or "").strip()
        if v:
            return v

    boxed = extract_last_boxed(existing_cot)
    if boxed:
        return boxed

    nums = re.findall(r"(-?\d+\s*/\s*\d+|-?\d+\.\d+|-?\d+)", existing_cot or "")
    if nums:
        return nums[-1].strip()

    return ""


# ============================================================
# Student
# ============================================================
def get_student(model_path: str, device: str, dtype: str, max_source_len: int, max_target_len: int) -> StudentScorer:
    global STUDENT
    with STUDENT_LOCK:
        if STUDENT is None:
            STUDENT = StudentScorer(StudentCfg(
                model_path=model_path,
                device=device,
                dtype=dtype,
                max_source_len=max_source_len,
                max_target_len=max_target_len,
            ))
    return STUDENT


# ============================================================
# Target selection
# ============================================================
def safe_float(x, default=0.0) -> float:
    try:
        v = float(x)
        if math.isnan(v) or math.isinf(v):
            return default
        return v
    except Exception:
        return default


def v3_like_step_score(step: str, idx: int, n_steps: int) -> float:
    words = word_count(step)
    anchors = count_math_anchors(step)
    low = step.lower()

    score = 0.0
    score += min(words / 40.0, 2.5)

    if anchors >= 3:
        score += 1.0
    if "=" in step:
        score += 0.6
    if any(x in low for x in ["therefore", "thus", "hence", "so", "it follows"]):
        score += 0.8
    if any(x in low for x in ["obviously", "clearly", "directly", "immediately"]):
        score += 1.0

    score += 0.6 * (idx / max(1, n_steps - 1))

    # Avoid editing the answer tail.
    if idx >= n_steps - 2:
        score -= 3.0
    if is_final_answer_step(step):
        score -= 4.0

    return score


def choose_targets(
    student: StudentScorer,
    question: str,
    steps: List[str],
    proxy_answer: str,
    topk: int,
) -> List[Dict[str, Any]]:
    n = len(steps)

    if not steps:
        return []

    try:
        with STUDENT_LOCK:
            infos = analyze_steps_with_student(
                student,
                question,
                steps,
                proxy_answer,
                cons_samples=0,
            )
    except Exception:
        infos = [{} for _ in steps]

    if not infos or len(infos) != len(steps):
        infos = [{} for _ in steps]

    targets = []
    for i, s in enumerate(steps):
        if i >= n - 2:
            continue
        if is_final_answer_step(s):
            continue

        info = infos[i] if i < len(infos) else {}
        heur = v3_like_step_score(s, i, n)
        delta = max(0.0, safe_float(info.get("delta_ans_ppl", 0.0), 0.0))
        ent = max(0.0, safe_float(info.get("step_entropy", 0.0), 0.0))
        jump = max(0.0, safe_float(info.get("jump_score", 0.0), 0.0))
        margin = safe_float(info.get("step_margin", 0.0), 0.0)

        # student-signal + v3 heuristic, but still conservative
        score = 0.65 * heur + 0.80 * delta + 0.22 * ent + 0.20 * jump - 0.10 * margin

        targets.append({
            "idx": i,
            "score": score,
            "heur": heur,
            "step_info": info,
        })

    targets.sort(key=lambda x: x["score"], reverse=True)

    if not targets:
        idx = max(0, len(steps) - 3)
        return [{
            "idx": idx,
            "score": 0.0,
            "heur": 0.0,
            "step_info": {},
        }]

    return targets[:max(1, topk)]


# ============================================================
# Prompt / API
# ============================================================
def build_feedback(target: Dict[str, Any]) -> str:
    info = target.get("step_info", {}) or {}
    return (
        f"- step_entropy={safe_float(info.get('step_entropy', 0.0), 0.0):.4f}\n"
        f"- step_margin={safe_float(info.get('step_margin', 0.0), 0.0):.4f}\n"
        f"- delta_ans_ppl={safe_float(info.get('delta_ans_ppl', 0.0), 0.0):.4f}\n"
        f"- jump_score={safe_float(info.get('jump_score', 0.0), 0.0):.4f}\n"
        "Interpretation: the target step may be difficult for a smaller student model. "
        "Make only a small local clarification. Do not change the final answer."
    )


def build_prompt(question: str, steps: List[str], target_idx: int, feedback: str) -> str:
    step_block = "\n".join([f"Step {i+1}: {s}" for i, s in enumerate(steps)])
    target_step = steps[target_idx]

    prev_text = "\n".join([
        f"Step {i+1}: {steps[i]}"
        for i in range(max(0, target_idx - 2), target_idx)
    ])
    next_text = "\n".join([
        f"Step {i+1}: {steps[i]}"
        for i in range(target_idx + 1, min(len(steps), target_idx + 3))
    ])

    if not prev_text.strip():
        prev_text = "(empty)"
    if not next_text.strip():
        next_text = "(empty)"

    return f"""
You are editing ONE local interior step in an existing math chain-of-thought.

Important goal:
- Make the reasoning easier for a smaller student model.
- Do NOT rewrite the whole solution.
- Do NOT change the final answer.
- Do NOT edit any boxed answer.
- Make the smallest useful local edit.

Problem:
{question}

Full existing solution:
{step_block}

Target step:
Step {target_idx + 1}: {target_step}

Previous local context:
{prev_text}

Next local context:
{next_text}

Student-side signals:
{feedback}

Return JSON only with exactly these four fields:
{{
  "step_split": "...",
  "bridge_insert": "...",
  "local_simplify": "...",
  "var_clarify": "..."
}}

Field requirements:
- step_split: split the target step into exactly 2 short steps using " || ".
- bridge_insert: one short bridge step to insert AFTER the target step.
- local_simplify: one concise replacement of the target step, preserving all important equations and variables.
- var_clarify: one concise replacement that clarifies symbols/variables in the target step.

Strict rules:
- Every field must be a real candidate.
- Keep candidates local and concise.
- Preserve equations, numbers, variables, and key mathematical symbols from the target step.
- Do not introduce new final answers.
- Do not mention boxed answer.
- Do not output markdown fences.
- Do not output vague text like "this leads to a manageable expression" unless it contains actual math details.
""".strip()


def is_quota_or_rate_error(e: Exception) -> bool:
    msg = str(e).lower()
    return (
        "429" in msg
        or "rate limit" in msg
        or "ratelimit" in msg
        or "too many requests" in msg
        or "insufficient_quota" in msg
        or "quota" in msg
        or "exceeded your current quota" in msg
        or "负载已饱和" in msg
    )


def teacher_generate(
    prompt: str,
    model: str,
    fallback_model: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    retries: int = 3,
) -> Tuple[str, str]:
    last_err = None

    models = [model]
    if fallback_model and fallback_model.strip() and fallback_model != model:
        models.append(fallback_model)

    for attempt in range(retries):
        for mm in models:
            try:
                out = call_llm(
                    prompt=prompt,
                    model=mm,
                    temp=temperature,
                    top_p=top_p,
                    max_tokens=max_tokens,
                    clean_md=False,
                )
                out = normalize_text(out)
                if out:
                    return out, mm
            except Exception as e:
                last_err = e
                if is_quota_or_rate_error(e):
                    continue

        time.sleep(1.0 * (attempt + 1))

    if last_err is not None:
        raise last_err

    return "", model


# ============================================================
# Candidate parsing
# ============================================================
def parse_candidates_json(raw: str, split_max_steps: int = 12) -> List[Dict[str, Any]]:
    txt = (raw or "").strip()
    if not txt:
        return []

    m = re.search(r"\{[\s\S]*\}", txt)
    if m:
        txt = m.group(0)

    try:
        obj = json.loads(txt)
    except Exception:
        return []

    out = []

    for typ in CAND_TYPES:
        val = normalize_text(str(obj.get(typ, "") or ""))
        if not val:
            continue

        if typ == "step_split":
            parts = [strip_step_prefix(x) for x in val.split("||")]
            parts = [clip_words(x, split_max_steps) for x in parts if x.strip()]
            if len(parts) == 2:
                out.append({
                    "type": typ,
                    "new_steps": parts,
                })
        else:
            one = strip_step_prefix(val)
            one = clip_words(one, split_max_steps + 8)
            if one:
                out.append({
                    "type": typ,
                    "new_steps": [one],
                })

    return out


# ============================================================
# Strict quality gate
# ============================================================
def has_balanced_basic_latex(text: str) -> bool:
    if not text:
        return False

    # Simple delimiter balance checks.
    pairs = [
        ("\\[", "\\]"),
        ("\\(", "\\)"),
    ]
    for a, b in pairs:
        if text.count(a) != text.count(b):
            return False

    # Curly brace rough balance.
    if text.count("{") != text.count("}"):
        return False

    # Avoid obviously truncated LaTeX commands.
    bad_endings = [
        "\\frac",
        "\\sqrt",
        "\\ln",
        "\\log",
        "\\left",
        "\\right",
        "\\begin",
        "\\end",
        "^",
        "_",
        "+",
        "-",
        "=",
        "(",
        "[",
        "{",
    ]

    stripped = text.strip()
    for b in bad_endings:
        if stripped.endswith(b):
            return False

    # Common broken fragments.
    broken_patterns = [
        r"\\frac\s*\{[^{}]*$",
        r"\\sqrt\s*\{[^{}]*$",
        r"\\ln\s*\([^)]*$",
        r"\\log\s*\([^)]*$",
        r"\\left\s*$",
        r"\\right\s*$",
        r"\[\s*$",
        r"\(\s*$",
    ]
    for pat in broken_patterns:
        if re.search(pat, text):
            return False

    return True


def has_bad_surface_form(text: str) -> Tuple[bool, str]:
    low = text.lower().strip()

    if not text:
        return True, "empty_candidate"

    if "```" in text:
        return True, "markdown_fence"

    if has_boxed(text):
        return True, "candidate_mentions_boxed"

    if re.match(r"^\s*\d+\s*:\s*", text):
        return True, "bad_number_colon_prefix"

    if re.match(r"^\s*[-*]\s*$", text):
        return True, "empty_bullet"

    vague = [
        "this leads to a more manageable expression",
        "we can solve this later",
        "this is clearer",
        "this helps us proceed",
        "continue the calculation",
    ]
    if any(x in low for x in vague) and count_math_anchors(text) < 2:
        return True, "vague_without_math"

    if not has_balanced_basic_latex(text):
        return True, "broken_latex_or_brackets"

    return False, "ok"


def apply_candidate(base_steps: List[str], target_idx: int, cand: Dict[str, Any], max_total_steps: int) -> List[str]:
    typ = cand["type"]
    units = [normalize_text(x) for x in cand.get("new_steps", []) if normalize_text(x)]

    if not units:
        return base_steps[:]

    if typ == "bridge_insert":
        out = base_steps[:target_idx + 1] + units + base_steps[target_idx + 1:]
    elif typ == "step_split":
        out = base_steps[:target_idx] + units[:2] + base_steps[target_idx + 1:]
    else:
        out = base_steps[:target_idx] + units[:1] + base_steps[target_idx + 1:]

    # Always preserve final two steps exactly.
    if len(base_steps) >= 1 and len(out) >= 1:
        out[-1] = base_steps[-1]
    if len(base_steps) >= 2 and len(out) >= 2:
        out[-2] = base_steps[-2]

    if len(out) > max_total_steps:
        return base_steps[:]

    return out


def strict_quality_gate(
    base_steps: List[str],
    edited_steps: List[str],
    target_idx: int,
    cand: Dict[str, Any],
    max_total_steps: int,
) -> Tuple[bool, str]:
    typ = cand.get("type", "")
    cand_steps = cand.get("new_steps", [])
    cand_text = join_steps(cand_steps)

    base_text = join_steps(base_steps)
    edited_text = join_steps(edited_steps)
    orig_step = base_steps[target_idx]

    if not cand_steps:
        return False, "empty_candidate"

    if len(edited_steps) > max_total_steps:
        return False, "too_many_steps"

    if is_final_answer_step(orig_step):
        return False, "target_is_final_answer"

    # Candidate surface / latex gate.
    for cs in cand_steps:
        bad, reason = has_bad_surface_form(cs)
        if bad:
            return False, reason

    # Do not change final answer.
    if has_boxed(base_text):
        if not has_boxed(edited_text):
            return False, "lost_boxed"

        old_box = extract_last_boxed(base_text)
        new_box = extract_last_boxed(edited_text)
        if old_box and new_box and old_box != new_box:
            return False, "changed_boxed_answer"

    # Global length gate.
    base_words = word_count(base_text)
    edited_words = word_count(edited_text)
    ratio = edited_words / max(1, base_words)

    if ratio < 0.88:
        return False, "global_too_short"
    if ratio > 1.16:
        return False, "global_too_long"

    # Local length gate.
    orig_words = word_count(orig_step)
    cand_words = word_count(cand_text)

    if cand_words == 0:
        return False, "empty_local_text"

    if typ == "bridge_insert":
        if cand_words > 26:
            return False, "bridge_too_long"
        if cand_words < 5:
            return False, "bridge_too_short"
    elif typ == "step_split":
        if len(cand_steps) != 2:
            return False, "split_not_two"
        if any(word_count(x) < 3 for x in cand_steps):
            return False, "split_piece_too_short"
        if any(word_count(x) > 24 for x in cand_steps):
            return False, "split_piece_too_long"
        # split should not destroy too much content from the original step
        if cand_words < max(8, int(orig_words * 0.55)):
            return False, "split_loses_too_much_content"
    else:
        if cand_words > max(28, int(orig_words * 1.05)):
            return False, "replacement_too_long"
        # If original step is long, replacement cannot be a tiny summary.
        if orig_words >= 35 and cand_words < int(orig_words * 0.62):
            return False, "replacement_too_short_for_long_step"
        if orig_words < 35 and cand_words < 5:
            return False, "replacement_too_short"

    # Anchor preservation.
    orig_anchor = count_math_anchors(orig_step)
    cand_anchor = count_math_anchors(cand_text)

    overlap = local_anchor_overlap(orig_step, cand_text)
    recall = anchor_recall_count(orig_step, cand_text)

    if typ in {"local_simplify", "var_clarify", "step_split"}:
        if orig_anchor >= 4 and cand_anchor < max(2, int(orig_anchor * 0.45)):
            return False, "lost_local_math_anchors"
        if overlap < 0.12 and recall < 0.18:
            return False, "local_anchor_overlap_too_low"

    if typ == "bridge_insert":
        # Bridge can introduce less overlap, but must still contain math or local variables.
        if cand_anchor < 1:
            return False, "bridge_without_math_anchor"
        if overlap < 0.04:
            return False, "bridge_unrelated"

    # Whole solution math anchor cannot drop too much.
    base_anchor = count_math_anchors(base_text)
    edited_anchor = count_math_anchors(edited_text)
    if base_anchor >= 5 and edited_anchor < int(base_anchor * 0.86):
        return False, "global_math_anchor_drop"

    # Avoid repeated duplicate line.
    edited_lines = [normalize_text(x) for x in edited_steps if normalize_text(x)]
    if len(edited_lines) != len(set(edited_lines)):
        return False, "duplicate_step"

    return True, "ok"


def cheap_candidate_score(
    base_steps: List[str],
    target_idx: int,
    cand: Dict[str, Any],
    target_score: float,
) -> Tuple[float, Dict[str, Any]]:
    typ = cand.get("type", "")
    orig_step = base_steps[target_idx]
    cand_text = join_steps(cand.get("new_steps", []))

    overlap = local_anchor_overlap(orig_step, cand_text)
    recall = anchor_recall_count(orig_step, cand_text)

    orig_words = word_count(orig_step)
    cand_words = word_count(cand_text)

    if typ == "bridge_insert":
        length_score = 1.0 if 6 <= cand_words <= 22 else 0.5
    else:
        ratio = cand_words / max(1, orig_words)
        if 0.65 <= ratio <= 1.10:
            length_score = 1.0
        elif 0.50 <= ratio <= 1.25:
            length_score = 0.6
        else:
            length_score = 0.15

    anchor_score = min(1.0, 0.55 * overlap + 0.45 * recall)
    type_bonus = TYPE_BONUS.get(typ, 0.0)
    student_bonus = min(0.35, max(0.0, target_score) * 0.03)

    score = 0.60 * anchor_score + 0.25 * length_score + type_bonus + student_bonus

    return score, {
        "anchor_overlap": overlap,
        "anchor_recall": recall,
        "length_score": length_score,
        "type_bonus": type_bonus,
        "student_bonus": student_bonus,
    }


def accept_candidate(typ: str, score: float) -> bool:
    if typ == "bridge_insert":
        return score >= 0.62
    if typ == "step_split":
        return score >= 0.60
    if typ == "local_simplify":
        return score >= 0.59
    if typ == "var_clarify":
        return score >= 0.59
    return score >= 0.62


# ============================================================
# Record
# ============================================================
def build_train_record(item: Dict, fixed_cot: str, debug_info: Dict) -> Dict:
    question = str(item.get("question", "")).strip()

    text = (
        "<|im_start|>system\n"
        f"{SYSTEM_PROMPT}<|im_end|>\n"
        "<|im_start|>user\n"
        f"Question: {question}<|im_end|>\n"
        "<|im_start|>assistant\n"
        f"Answer: {fixed_cot}"
    )

    return {
        "sample_id": item.get("sample_id", ""),
        "orig_idx": item.get("orig_idx", -1),
        "text": text,
        "question": question,
        "answer": fixed_cot,
        "data_source": item.get("data_source", ""),
        "ability": item.get("ability", ""),
        "extra_info": item.get("extra_info", {}),
        "fix_debug": debug_info,
    }


# ============================================================
# Process one
# ============================================================
def process_one(
    item: Dict,
    model: str,
    fallback_model: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    student_model_path: str,
    student_device: str,
    student_dtype: str,
    student_max_source_len: int,
    student_max_target_len: int,
    target_topk: int,
    split_max_steps: int,
    max_total_steps: int,
) -> Dict:
    q = str(item.get("question", "")).strip()
    existing_cot = extract_existing_cot(item)

    if not q or not existing_cot:
        raise ValueError("missing question or existing cot")

    base_steps = split_steps(existing_cot)
    if len(base_steps) < 3:
        raise ValueError("too_few_steps")

    proxy_answer = get_proxy_answer(item, existing_cot)

    student = get_student(
        student_model_path,
        student_device,
        student_dtype,
        student_max_source_len,
        student_max_target_len,
    )

    targets = choose_targets(
        student=student,
        question=q,
        steps=base_steps,
        proxy_answer=proxy_answer,
        topk=target_topk,
    )

    eval_infos = []
    valid = []

    actual_model_used = ""

    for target in targets:
        target_idx = int(target["idx"])
        feedback = build_feedback(target)
        prompt = build_prompt(q, base_steps, target_idx, feedback)

        raw, actual_model_used = teacher_generate(
            prompt=prompt,
            model=model,
            fallback_model=fallback_model,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            retries=3,
        )

        cands = parse_candidates_json(raw, split_max_steps=split_max_steps)

        eval_infos.append({
            "target_idx": target_idx,
            "target_1based": target_idx + 1,
            "target_score": float(target.get("score", 0.0)),
            "raw_preview": raw[:240],
            "n_candidates": len(cands),
        })

        for cand in cands:
            edited_steps = apply_candidate(
                base_steps,
                target_idx,
                cand,
                max_total_steps=max_total_steps,
            )

            changed = join_steps(edited_steps) != join_steps(base_steps)
            ok, gate_reason = strict_quality_gate(
                base_steps=base_steps,
                edited_steps=edited_steps,
                target_idx=target_idx,
                cand=cand,
                max_total_steps=max_total_steps,
            )

            score = -1.0
            meta = {}

            if ok and changed:
                score, meta = cheap_candidate_score(
                    base_steps,
                    target_idx,
                    cand,
                    float(target.get("score", 0.0)),
                )
                accepted = accept_candidate(cand.get("type", ""), score)
            else:
                accepted = False

            info = {
                "target_idx": target_idx,
                "target_1based": target_idx + 1,
                "cand_type": cand.get("type", ""),
                "cand_steps": cand.get("new_steps", []),
                "changed": changed,
                "gate_ok": ok,
                "gate_reason": gate_reason,
                "cheap_score": score,
                "accepted": accepted,
            }
            info.update(meta)
            eval_infos.append(info)

            if accepted:
                valid.append((score, cand, edited_steps, meta, target_idx, gate_reason))

    if valid:
        valid.sort(key=lambda x: x[0], reverse=True)
        best_score, best_cand, best_steps, best_meta, chosen_target_idx, gate_reason = valid[0]

        fixed_cot = join_steps(best_steps)
        changed = True
        chosen_type = best_cand.get("type", "keep")
        chosen_steps = best_cand.get("new_steps", [])
        reason = "best_valid_local_candidate"
        final_steps = best_steps
    else:
        fixed_cot = join_steps(base_steps)
        changed = False
        chosen_type = "keep"
        chosen_steps = []
        best_score = None
        best_meta = {}
        chosen_target_idx = int(targets[0]["idx"]) if targets else 0
        reason = "no_valid_candidate_keep_original"
        final_steps = base_steps

    base_text = join_steps(base_steps)

    debug_info = {
        "version": "v8_student_signal_minfix_gate",
        "requested_model": model,
        "actual_model_used": actual_model_used,
        "proxy_answer": proxy_answer,
        "chosen_target_idx": chosen_target_idx,
        "chosen_target_1based": chosen_target_idx + 1,
        "chosen_candidate_type": chosen_type,
        "chosen_candidate_steps": chosen_steps,
        "chosen_score": best_score,
        "chosen_meta": best_meta,
        "changed": bool(changed),
        "fallback": not bool(changed),
        "reason": reason,
        "base_n_steps": len(base_steps),
        "final_n_steps": len(final_steps),
        "base_words": word_count(base_text),
        "final_words": word_count(fixed_cot),
        "base_math_anchors": count_math_anchors(base_text),
        "final_math_anchors": count_math_anchors(fixed_cot),
        "candidate_eval_infos": eval_infos,
    }

    return build_train_record(item, fixed_cot, debug_info)


# ============================================================
# CLI
# ============================================================
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input_jsonl", type=str, default="/data/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_final.jsonl")
    parser.add_argument("--output_jsonl", type=str, default="/data/xzh/gap_repro/data/srft_openr1_math_46k_fixed100_gpt4omini_cot_v8_student_signal_minfix_gate.jsonl")
    parser.add_argument("--max_samples", type=int, default=100)

    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--fallback_model", type=str, default="")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_tokens", type=int, default=450)

    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--flush_every", type=int, default=10)

    parser.add_argument("--student_model_path", type=str, required=True)
    parser.add_argument("--student_device", type=str, default="cuda")
    parser.add_argument("--student_dtype", type=str, default="float16")
    parser.add_argument("--student_max_source_len", type=int, default=1024)
    parser.add_argument("--student_max_target_len", type=int, default=128)

    parser.add_argument("--target_topk", type=int, default=2)
    parser.add_argument("--split_max_steps", type=int, default=12)
    parser.add_argument("--max_total_steps", type=int, default=18)

    args = parser.parse_args()

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.makedirs(os.path.dirname(args.output_jsonl), exist_ok=True)

    rows = load_jsonl(args.input_jsonl, max_samples=args.max_samples)
    done_ids = read_done_ids(args.output_jsonl)
    pending = [x for x in rows if str(x.get("sample_id", "")).strip() not in done_ids]

    print("=" * 100)
    print("Local step fix v8 student-signal-minfix-gate")
    print(f"Loaded rows: {len(rows)}")
    print(f"Already done: {len(done_ids)}")
    print(f"Pending: {len(pending)}")
    print(f"output_jsonl={args.output_jsonl}")
    print(f"num_workers={args.num_workers}")
    print(f"teacher_model={args.model}")
    print(f"fallback_model={args.fallback_model}")
    print(f"student_model_path={args.student_model_path}")
    print(f"target_topk={args.target_topk}")
    print(f"split_max_steps={args.split_max_steps}")
    print(f"max_total_steps={args.max_total_steps}")
    print("=" * 100)

    buffer: List[Dict] = []
    changed_counter = 0
    cand_counter = Counter()
    reason_counter = Counter()
    gate_reject_counter = Counter()
    base_steps_sum = 0
    max_base_steps = 0

    def flush():
        nonlocal buffer
        if buffer:
            append_jsonl(args.output_jsonl, buffer)
            buffer = []

    with ThreadPoolExecutor(max_workers=args.num_workers) as ex:
        futures = {}
        for item in pending:
            fut = ex.submit(
                process_one,
                item,
                args.model,
                args.fallback_model,
                args.temperature,
                args.top_p,
                args.max_tokens,
                args.student_model_path,
                args.student_device,
                args.student_dtype,
                args.student_max_source_len,
                args.student_max_target_len,
                args.target_topk,
                args.split_max_steps,
                args.max_total_steps,
            )
            futures[fut] = item

        pbar = tqdm(total=len(pending), desc="Local step fix v8 gate")

        for fut in as_completed(futures):
            item = futures[fut]
            sid = str(item.get("sample_id", "")).strip()

            try:
                out = fut.result()
                dbg = out.get("fix_debug", {})

                if dbg.get("changed", False):
                    changed_counter += 1

                cand_type = str(dbg.get("chosen_candidate_type", "keep"))
                reason = str(dbg.get("reason", "NA"))

                cand_counter[cand_type] += 1
                reason_counter[reason] += 1

                for info in dbg.get("candidate_eval_infos", []):
                    gr = info.get("gate_reason")
                    if gr and gr != "ok":
                        gate_reject_counter[str(gr)] += 1

                base_n = int(dbg.get("base_n_steps", 0))
                base_steps_sum += base_n
                max_base_steps = max(max_base_steps, base_n)

                buffer.append(out)

                if len(buffer) >= args.flush_every:
                    flush()

                pbar.set_postfix({
                    "changed": changed_counter,
                    "type": cand_type,
                    "steps": f"{dbg.get('base_n_steps', 0)}->{dbg.get('final_n_steps', 0)}",
                })

            except Exception as e:
                print(f"[ERROR] sample_id={sid} failed: {e}")

            pbar.update(1)

        pbar.close()

    flush()

    total_done = len(pending)
    changed_ratio = changed_counter / total_done if total_done else 0.0
    avg_base_steps = base_steps_sum / total_done if total_done else 0.0

    print("=" * 100)
    print(f"changed={changed_counter}/{total_done} ({changed_ratio:.4f})")
    print("candidate_types=", dict(cand_counter))
    print("reasons=", dict(reason_counter))
    print("gate_reject_top20=", dict(gate_reject_counter.most_common(20)))
    print(f"avg_base_steps={avg_base_steps:.2f}")
    print(f"max_base_steps={max_base_steps}")
    print(f"Done. Saved to: {args.output_jsonl}")
    print("=" * 100)


if __name__ == "__main__":
    main()