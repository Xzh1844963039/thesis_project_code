# gap_repro/fix_existing_cot_local_step_v10_gapaware_controller_v3.py
# -*- coding: utf-8 -*-
"""
V10 Gap-aware Controller for local CoT repair.

Design:
- inherit v3's local minimal edit principle;
- inherit v6's student-aware target localization;
- inherit v7's multi-candidate pool, but replace cheap accept logic with thesis-aligned R/Q scoring;
- avoid full-chain rewrite, low-value bridge, future leakage, and all-keep collapse.

Expected dependencies in /data/xzh/gap_repro:
- llm_api.py with call_llm(...)
- src/student_scorer.py with StudentScorer, StudentCfg
- src/step_metrics.py with analyze_steps_with_student
"""

import argparse
import json
import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

from llm_api import call_llm
from tqdm import tqdm

try:
    from src.student_scorer import StudentScorer, StudentCfg
    from src.step_metrics import analyze_steps_with_student
except Exception:
    StudentScorer = None
    StudentCfg = None
    analyze_steps_with_student = None


SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."

STUDENT = None
STUDENT_LOCK = threading.Lock()

CAND_TYPES = [
    "pedagogical_rewrite",
    "bridge_insert",
    "step_split",
    "local_clarification",
    "local_correction",
]

LOW_VALUE_PATTERNS = [
    r"^this means\b",
    r"^thus\b",
    r"^therefore\b",
    r"^now we\b",
    r"^we can see\b",
    r"^it is clear\b",
    r"^clearly\b",
    r"^obviously\b",
    r"^so\b",
]


# -----------------------------
# IO
# -----------------------------
def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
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


def append_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


# -----------------------------
# Text utils
# -----------------------------
def normalize_text(s: str) -> str:
    s = (s or "").replace("\r", "\n").strip()
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s


def clip_words(s: str, max_words: int = 42) -> str:
    s = normalize_text(s)
    words = re.findall(r"\S+", s)
    if len(words) <= max_words:
        return s
    return " ".join(words[:max_words]).strip()


def extract_existing_cot(item: Dict[str, Any]) -> str:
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


def split_steps(text: str, max_steps: int = 14) -> List[str]:
    text = normalize_text(text)
    if not text:
        return []

    lines = [x.strip() for x in text.split("\n") if x.strip()]
    if len(lines) >= 4:
        out = lines
    else:
        parts = re.split(r"(?=(?:^|\s)(?:Step\s*\d+[:.]|\d+[.)]))", text)
        parts = [x.strip() for x in parts if x.strip()]
        if len(parts) >= 4:
            out = parts
        else:
            sents = re.split(r"(?<=[\.\!\?。])\s+", text)
            out = [x.strip() for x in sents if x.strip()] or [text]

    if len(out) <= max_steps:
        return out

    # Keep early/middle/final structure without exploding scoring cost.
    head = out[: max_steps - 3]
    tail = out[-3:]
    return head + tail


def join_steps(steps: List[str]) -> str:
    return "\n".join([x.strip() for x in steps if x.strip()]).strip()


def count_math_anchors(text: str) -> int:
    if not text:
        return 0
    score = 0
    score += len(re.findall(r"\\[A-Za-z]+", text))
    score += len(re.findall(r"-?\d+(?:\.\d+)?", text))
    score += text.count("=")
    score += text.count("^")
    score += text.count("_")
    return score


def math_anchor_set(text: str) -> set:
    text = text or ""
    toks = set(re.findall(r"\\[A-Za-z]+|-?\d+(?:\.\d+)?|[a-zA-Z]\w*|[=+\-*/^]", text))
    return toks


def anchor_overlap(a: str, b: str) -> float:
    sa, sb = math_anchor_set(a), math_anchor_set(b)
    if not sa:
        return 0.5
    return len(sa & sb) / max(1, len(sa))


def has_boxed(text: str) -> bool:
    return bool(re.search(r"\\boxed\s*\{", text or ""))


def extract_last_boxed(text: str) -> str:
    if not text:
        return ""
    ms = re.findall(r"\\boxed\s*\{([\s\S]*?)\}", text)
    return ms[-1].strip() if ms else ""


def extract_proxy_final_answer(existing_cot: str, item: Optional[Dict[str, Any]] = None) -> str:
    if item is not None:
        extra = item.get("extra_info", {}) or {}
        for k in ["answer", "final_answer", "target", "gt_answer"]:
            if k in extra and str(extra[k]).strip():
                return str(extra[k]).strip()

    text = normalize_text(existing_cot)
    boxed = extract_last_boxed(text)
    if boxed:
        return boxed

    m = re.search(r"(Final Answer|Answer)\s*[:：]\s*([^\n\r]+)", text, flags=re.I)
    if m:
        return m.group(2).strip()

    nums = re.findall(r"(-?\d+\s*/\s*\d+|-?\d+\.\d+|-?\d+)", text)
    if nums:
        return nums[-1].strip()

    lines = [x.strip() for x in text.splitlines() if x.strip()]
    return lines[-1] if lines else ""


def is_final_answer_step(s: str) -> bool:
    low = (s or "").lower()
    return has_boxed(s) or "final answer" in low or low.startswith("answer:")


# -----------------------------
# Numeric helpers
# -----------------------------
def safe_float(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
        if math.isnan(v) or math.isinf(v):
            return default
        return v
    except Exception:
        return default


def minmax(vals: List[float]) -> List[float]:
    if not vals:
        return []
    vals = [safe_float(v, 0.0) for v in vals]
    mn, mx = min(vals), max(vals)
    if abs(mx - mn) < 1e-12:
        return [0.0 for _ in vals]
    return [(v - mn) / (mx - mn + 1e-12) for v in vals]


# -----------------------------
# Target scoring R_i = .40 O + .40 D + .20 S
# -----------------------------
def heuristic_step_scores(steps: List[str]) -> List[float]:
    scores = []
    n = len(steps)
    for i, s in enumerate(steps):
        words = len(re.findall(r"\S+", s))
        anchors = count_math_anchors(s)
        low = s.lower()

        score = 0.0
        score += min(words / 42.0, 2.2)
        score += min(anchors / 4.0, 1.4)
        score += 0.25 if "=" in s else 0.0
        score += 0.35 if any(x in low for x in ["therefore", "thus", "hence", "so", "it follows"]) else 0.0
        score += 0.55 if any(x in low for x in ["obviously", "clearly", "directly", "immediately"]) else 0.0
        score += 0.25 * (i / max(1, n - 1))
        if is_final_answer_step(s):
            score -= 1.0
        scores.append(score)
    return scores


def compute_target_scores(
    question: str,
    steps: List[str],
    proxy_answer: str,
    cons_samples: int = 0,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    n = len(steps)
    if n == 0:
        return [], {"reason": "empty_steps"}

    infos = []
    if STUDENT is not None and analyze_steps_with_student is not None and proxy_answer.strip() and n > 1:
        try:
            with STUDENT_LOCK:
                infos = analyze_steps_with_student(
                    STUDENT,
                    question,
                    steps,
                    proxy_answer,
                    cons_samples=int(cons_samples),
                )
        except Exception as e:
            infos = []
            student_err = repr(e)
        else:
            student_err = ""
    else:
        student_err = "no_student_or_proxy"

    if not infos or len(infos) != n:
        infos = [{} for _ in steps]
        used_student = False
    else:
        used_student = True

    outcome_raw = []
    difficulty_raw = []
    structural_raw = []

    heur = heuristic_step_scores(steps)

    for i, (s, info) in enumerate(zip(steps, infos)):
        delta_ans_ppl = max(0.0, safe_float(info.get("delta_ans_ppl", 0.0), 0.0))
        ans_ppl = max(0.0, safe_float(info.get("ans_ppl", 0.0), 0.0))
        step_ppl = max(1.0, safe_float(info.get("step_ppl", 1.0), 1.0))
        step_entropy = max(0.0, safe_float(info.get("step_entropy", 0.0), 0.0))
        step_margin = safe_float(info.get("step_margin", 0.0), 0.0)
        jump_score = max(0.0, safe_float(info.get("jump_score", 0.0), 0.0))
        token_len = max(1, int(safe_float(info.get("token_len", len(re.findall(r'\S+', s))), 1)))

        O = 0.75 * delta_ans_ppl + 0.10 * math.log(max(1.0, ans_ppl)) + 0.15 * heur[i]
        D = 0.42 * math.log(max(1.0, step_ppl)) + 0.30 * step_entropy + 0.22 * jump_score - 0.12 * step_margin + 0.10 * math.log(token_len)
        S = (
            0.45 * min(count_math_anchors(s) / 5.0, 2.0)
            + 0.20 * (1.0 if "=" in s else 0.0)
            + 0.20 * min(len(re.findall(r"\S+", s)) / 45.0, 1.5)
            + 0.15 * (1.0 if any(x in s.lower() for x in ["therefore", "thus", "hence", "so", "it follows"]) else 0.0)
        )

        # avoid wasting edits on pure setup or final answer line
        if i == 0 and n >= 4:
            O *= 0.70
            D *= 0.70
        if i >= n - 1 or is_final_answer_step(s):
            O *= 0.40
            D *= 0.40
            S *= 0.50

        outcome_raw.append(O)
        difficulty_raw.append(D)
        structural_raw.append(S)

    O_norm = minmax(outcome_raw)
    D_norm = minmax(difficulty_raw)
    S_norm = minmax(structural_raw)

    targets = []
    for i in range(n):
        R = 0.40 * O_norm[i] + 0.40 * D_norm[i] + 0.20 * S_norm[i]
        if i >= n - 1 or is_final_answer_step(steps[i]):
            R -= 0.25
        targets.append({
            "idx": i,
            "step_1based": i + 1,
            "R": R,
            "O": O_norm[i],
            "D": D_norm[i],
            "S": S_norm[i],
            "O_raw": outcome_raw[i],
            "D_raw": difficulty_raw[i],
            "S_raw": structural_raw[i],
            "text": steps[i],
            "student_info": infos[i],
        })

    targets.sort(key=lambda x: x["R"], reverse=True)

    return targets, {
        "used_student": used_student,
        "student_error": student_err,
        "outcome_raw": outcome_raw,
        "difficulty_raw": difficulty_raw,
        "structural_raw": structural_raw,
    }


def build_feedback(target: Dict[str, Any]) -> str:
    info = target.get("student_info", {}) or {}
    return (
        f"Target score R={target.get('R', 0.0):.4f}, "
        f"O={target.get('O', 0.0):.4f}, D={target.get('D', 0.0):.4f}, S={target.get('S', 0.0):.4f}.\n"
        "Student-side signals:\n"
        f"- step_ppl={safe_float(info.get('step_ppl', 0.0), 0.0):.4f}\n"
        f"- step_entropy={safe_float(info.get('step_entropy', 0.0), 0.0):.4f}\n"
        f"- step_margin={safe_float(info.get('step_margin', 0.0), 0.0):.4f}\n"
        f"- delta_ans_ppl={safe_float(info.get('delta_ans_ppl', 0.0), 0.0):.4f}\n"
        f"- jump_score={safe_float(info.get('jump_score', 0.0), 0.0):.4f}\n"
        "Interpretation: repair this region only if the edit makes the step easier to follow "
        "while preserving the original solution path and final answer."
    )


# -----------------------------
# Teacher candidate generation
# -----------------------------
def build_candidate_prompt(question: str, steps: List[str], target_idx: int, feedback: str) -> str:
    target = steps[target_idx]
    prev_text = "\n".join(
        [f"Step {i+1}: {steps[i]}" for i in range(max(0, target_idx - 2), target_idx)]
    ) or "(empty)"
    next_text = "\n".join(
        [f"Step {i+1}: {steps[i]}" for i in range(target_idx + 1, min(len(steps), target_idx + 3))]
    ) or "(empty)"

    # Full outline helps preserve path, but instructions force local edit only.
    outline = "\n".join([f"Step {i+1}: {s}" for i, s in enumerate(steps)])

    return f"""
You are a local editor for mathematical Chain-of-Thought training data.

The goal is NOT to make the solution longer. The goal is to make the selected local step more learnable for a smaller student model.

Problem:
{question}

Full original reasoning outline:
{outline}

Target step:
Step {target_idx + 1}: {target}

Previous local context:
{prev_text}

Next local context:
{next_text}

Student feedback:
{feedback}

Generate several LOCAL repair candidates. Return JSON only:

{{
  "candidates": [
    {{
      "type": "pedagogical_rewrite",
      "new_steps": ["one clearer replacement for the target step"],
      "rationale": "short reason"
    }},
    {{
      "type": "bridge_insert",
      "new_steps": ["one bridge step inserted after the target step"],
      "rationale": "short reason"
    }},
    {{
      "type": "step_split",
      "new_steps": ["first finer sub-step replacing target", "second finer sub-step replacing target"],
      "rationale": "short reason"
    }},
    {{
      "type": "local_clarification",
      "new_steps": ["one concise clarification replacing the target step"],
      "rationale": "short reason"
    }},
    {{
      "type": "local_correction",
      "new_steps": ["one locally corrected replacement if the target has a local issue"],
      "rationale": "short reason"
    }}
  ]
}}

Hard rules:
- Edit ONLY the target step region.
- Do NOT rewrite the whole solution.
- Do NOT add generic sentences such as "This means", "Thus, we can see", or "Now we".
- Do NOT introduce a formula or fact that only appears later and is not justified by the local context.
- Preserve numbers, variables, and equations from the target when they are mathematically important.
- A candidate should usually be 1 short step; step_split may be 2 short steps.
- Do NOT change the final answer or boxed answer.
- If a type is not useful, still provide a conservative local candidate rather than empty output.
""".strip()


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
    models = [model] + ([fallback_model] if fallback_model and fallback_model != model else [])
    for k in range(retries):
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
        time.sleep(1.2 * (k + 1))
    if last_err is not None:
        raise last_err
    return "", model


def parse_candidates_json(raw: str) -> List[Dict[str, Any]]:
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

    raw_cands = obj.get("candidates", [])
    if isinstance(raw_cands, dict):
        raw_cands = list(raw_cands.values())
    if not isinstance(raw_cands, list):
        return []

    out = []
    for c in raw_cands:
        if not isinstance(c, dict):
            continue
        typ = str(c.get("type", "")).strip()
        if typ not in CAND_TYPES:
            continue
        new_steps = c.get("new_steps", [])
        if isinstance(new_steps, str):
            new_steps = [new_steps]
        if not isinstance(new_steps, list):
            continue

        cleaned = []
        for s in new_steps:
            s = normalize_text(str(s))
            s = re.sub(r"^Step\s*\d+\s*[:.)]\s*", "", s, flags=re.I).strip()
            s = clip_words(s, 48)
            if s:
                cleaned.append(s)

        if typ != "step_split":
            cleaned = cleaned[:1]
        else:
            cleaned = cleaned[:2]

        if not cleaned:
            continue
        if typ == "step_split" and len(cleaned) < 2:
            continue

        out.append({
            "type": typ,
            "new_steps": cleaned,
            "rationale": normalize_text(str(c.get("rationale", "")))[:240],
        })

    # Deduplicate by type/text.
    seen = set()
    dedup = []
    for c in out:
        key = (c["type"], " ".join(c["new_steps"]).lower())
        if key in seen:
            continue
        seen.add(key)
        dedup.append(c)
    return dedup


# -----------------------------
# Candidate apply / prefilter / scoring
# -----------------------------
def apply_candidate(base_steps: List[str], target_idx: int, cand: Dict[str, Any], max_total_steps: int) -> List[str]:
    typ = cand.get("type", "")
    new_units = [normalize_text(x) for x in cand.get("new_steps", []) if normalize_text(x)]
    if not new_units:
        return base_steps[:]

    if typ == "bridge_insert":
        out = base_steps[:target_idx + 1] + new_units[:1] + base_steps[target_idx + 1:]
    else:
        out = base_steps[:target_idx] + new_units + base_steps[target_idx + 1:]

    # Preserve final answer tail unless we are explicitly editing the tail, which target scoring normally avoids.
    if len(base_steps) >= 1 and len(out) >= 1 and target_idx < len(base_steps) - 2:
        out[-1] = base_steps[-1]
    if len(base_steps) >= 2 and len(out) >= 2 and target_idx < len(base_steps) - 3:
        out[-2] = base_steps[-2]

    if len(out) > max_total_steps:
        return base_steps[:]
    return out


def is_low_value_step(s: str) -> bool:
    low = normalize_text(s).lower()
    if len(re.findall(r"\S+", low)) < 5 and count_math_anchors(low) == 0:
        return True
    return any(re.search(p, low) for p in LOW_VALUE_PATTERNS)


def prefilter_candidate(
    base_steps: List[str],
    target_idx: int,
    cand: Dict[str, Any],
    edited_steps: List[str],
    max_total_steps: int,
) -> Tuple[bool, str]:
    if not cand.get("new_steps"):
        return False, "empty_candidate"

    base_text = join_steps(base_steps)
    edited_text = join_steps(edited_steps)
    target_text = base_steps[target_idx]
    cand_text = " ".join(cand.get("new_steps", []))

    if edited_text == base_text:
        return False, "unchanged"

    if len(edited_steps) > max_total_steps:
        return False, "too_many_total_steps"

    base_words = len(re.findall(r"\S+", base_text))
    edited_words = len(re.findall(r"\S+", edited_text))
    if edited_words > max(base_words + 55, int(base_words * 1.16)):
        return False, "global_too_long"

    local_new_words = len(re.findall(r"\S+", cand_text))
    if local_new_words > 92:
        return False, "local_too_long"

    if cand["type"] != "step_split" and len(cand.get("new_steps", [])) > 1:
        return False, "too_many_new_steps"

    if cand["type"] == "bridge_insert" and is_low_value_step(cand_text):
        return False, "low_value_bridge"

    if is_low_value_step(cand_text) and count_math_anchors(target_text) >= 2:
        return False, "low_value_edit"

    base_anchor = count_math_anchors(base_text)
    edited_anchor = count_math_anchors(edited_text)
    if base_anchor >= 4 and edited_anchor < max(1, int(base_anchor * 0.72)):
        return False, "lost_global_math_anchors"

    target_anchor = count_math_anchors(target_text)
    local_overlap = anchor_overlap(target_text, cand_text)
    if target_anchor >= 3 and cand["type"] != "bridge_insert" and local_overlap < 0.35:
        return False, "lost_target_anchors"

    if has_boxed(base_text) and not has_boxed(edited_text):
        return False, "lost_boxed"

    # Avoid candidates that copy the next step almost verbatim as a fake bridge.
    if target_idx + 1 < len(base_steps):
        next_overlap = anchor_overlap(cand_text, base_steps[target_idx + 1])
        text_sim = lexical_jaccard(cand_text, base_steps[target_idx + 1])
        if cand["type"] == "bridge_insert" and text_sim > 0.72 and next_overlap > 0.72:
            return False, "copies_next_step"

    return True, "ok"


def lexical_jaccard(a: str, b: str) -> float:
    ta = set(re.findall(r"[A-Za-z0-9_\\]+", (a or "").lower()))
    tb = set(re.findall(r"[A-Za-z0-9_\\]+", (b or "").lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / max(1, len(ta | tb))


def score_answer_ppl(question: str, reasoning: str, answer: str) -> Optional[float]:
    if STUDENT is None or not answer.strip():
        return None
    try:
        with STUDENT_LOCK:
            out = STUDENT.score_answer(question, reasoning, answer)
        if isinstance(out, dict):
            for k in ["ppl", "ans_ppl", "answer_ppl", "loss", "ans_loss"]:
                if k in out:
                    v = safe_float(out[k], None)
                    return v
        return safe_float(out, None)
    except Exception:
        return None


def local_difficulty_after(question: str, steps: List[str], proxy_answer: str, idx: int) -> Optional[float]:
    if STUDENT is None or analyze_steps_with_student is None or not proxy_answer.strip():
        return None
    try:
        with STUDENT_LOCK:
            infos = analyze_steps_with_student(STUDENT, question, steps, proxy_answer, cons_samples=0)
        if not infos:
            return None
        idx = max(0, min(idx, len(infos) - 1))
        info = infos[idx]
        return (
            0.50 * math.log(max(1.0, safe_float(info.get("step_ppl", 1.0), 1.0)))
            + 0.30 * safe_float(info.get("step_entropy", 0.0), 0.0)
            + 0.20 * safe_float(info.get("jump_score", 0.0), 0.0)
            - 0.10 * safe_float(info.get("step_margin", 0.0), 0.0)
        )
    except Exception:
        return None


def candidate_Q_score(
    question: str,
    base_steps: List[str],
    edited_steps: List[str],
    target_idx: int,
    cand: Dict[str, Any],
    proxy_answer: str,
    base_ans_ppl: Optional[float],
    base_local_diff: Optional[float],
) -> Tuple[float, Dict[str, Any]]:
    base_text = join_steps(base_steps)
    edited_text = join_steps(edited_steps)
    cand_text = " ".join(cand.get("new_steps", []))

    # A: answer recoverability. If no student score, use structural answer preservation.
    edited_ans_ppl = score_answer_ppl(question, edited_text, proxy_answer)
    if base_ans_ppl is not None and edited_ans_ppl is not None:
        # near or better is good; tolerance around 12%.
        rel = (edited_ans_ppl - base_ans_ppl) / max(1e-6, abs(base_ans_ppl))
        A = max(0.0, min(1.0, 1.0 - max(0.0, rel) / 0.18))
    else:
        A = 1.0 if (not has_boxed(base_text) or has_boxed(edited_text)) else 0.2

    # G: learnability gain. Prefer lower local difficulty, but also reward step_split/clarification if no scorer.
    edited_local_diff = local_difficulty_after(question, edited_steps, proxy_answer, min(target_idx, len(edited_steps) - 1))
    if base_local_diff is not None and edited_local_diff is not None:
        gain = (base_local_diff - edited_local_diff) / max(1e-6, abs(base_local_diff) + 1.0)
        G = max(0.0, min(1.0, 0.50 + 2.0 * gain))
    else:
        type_prior = {
            "pedagogical_rewrite": 0.70,
            "bridge_insert": 0.62,
            "step_split": 0.78,
            "local_clarification": 0.68,
            "local_correction": 0.58,
        }.get(cand.get("type", ""), 0.50)
        density = min(len(re.findall(r"\S+", base_steps[target_idx])) / 45.0, 1.0)
        G = max(0.0, min(1.0, type_prior + 0.12 * density))

    # F: structural fidelity.
    base_anchor = count_math_anchors(base_text)
    edited_anchor = count_math_anchors(edited_text)
    global_anchor_ratio = min(1.0, edited_anchor / max(1.0, base_anchor))
    local_overlap = anchor_overlap(base_steps[target_idx], cand_text)
    if cand.get("type") == "bridge_insert":
        local_overlap = max(local_overlap, 0.55)
    final_preserved = 1.0 if ((not has_boxed(base_text)) or extract_last_boxed(base_text) == extract_last_boxed(edited_text)) else 0.0
    F = max(0.0, min(1.0, 0.45 * global_anchor_ratio + 0.35 * local_overlap + 0.20 * final_preserved))

    # C: edit cost.
    base_words = len(re.findall(r"\S+", base_text))
    edited_words = len(re.findall(r"\S+", edited_text))
    word_growth = max(0.0, (edited_words - base_words) / max(1.0, base_words))
    step_growth = max(0.0, (len(edited_steps) - len(base_steps)) / max(1.0, len(base_steps)))
    disruption = 1.0 - lexical_jaccard(base_steps[target_idx], cand_text)
    if cand.get("type") == "bridge_insert":
        disruption *= 0.55
    C = max(0.0, min(1.0, 0.45 * word_growth / 0.18 + 0.25 * step_growth / 0.20 + 0.30 * disruption))

    Q = 0.35 * A + 0.35 * G + 0.20 * F - 0.10 * C
    return Q, {
        "Q_terms": {
            "A_answer_recoverability": A,
            "G_learnability_gain": G,
            "F_structural_fidelity": F,
            "C_edit_cost": C,
            "Q": Q,
        },
        "base_ans_ppl": base_ans_ppl,
        "edited_ans_ppl": edited_ans_ppl,
        "base_local_diff": base_local_diff,
        "edited_local_diff": edited_local_diff,
        "global_anchor_ratio": global_anchor_ratio,
        "local_anchor_overlap": local_overlap,
        "word_growth": word_growth,
        "step_growth": step_growth,
    }


# -----------------------------
# Main process
# -----------------------------
def build_train_record(item: Dict[str, Any], fixed_cot: str, debug_info: Dict[str, Any]) -> Dict[str, Any]:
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


def process_one(
    item: Dict[str, Any],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    question = str(item.get("question", "")).strip()
    existing_cot = extract_existing_cot(item)
    if not question or not existing_cot:
        raise ValueError("missing question or existing cot")

    base_steps = split_steps(existing_cot, max_steps=args.split_max_steps)
    if not base_steps:
        raise ValueError("cannot split existing cot")

    proxy_answer = extract_proxy_final_answer(existing_cot, item)
    targets, target_meta = compute_target_scores(question, base_steps, proxy_answer, cons_samples=args.cons_samples)
    if not targets:
        fixed_cot = join_steps(base_steps)
        return build_train_record(item, fixed_cot, {
            "version": "v10_gapaware_controller_v3",
            "changed": False,
            "reason": "no_targets",
        })

    top_targets = targets[: max(1, args.target_topk)]
    all_eval_infos = []
    valid = []
    teacher_candidate_count = 0
    main_valid_count = 0
    backup_valid_count = 0

    base_text = join_steps(base_steps)
    base_ans_ppl = score_answer_ppl(question, base_text, proxy_answer)

    for target in top_targets:
        target_idx = int(target["idx"])
        feedback = build_feedback(target)
        prompt = build_candidate_prompt(question, base_steps, target_idx, feedback)
        raw, actual_model = teacher_generate(
            prompt,
            args.model,
            args.fallback_model,
            args.temperature,
            args.top_p,
            args.max_tokens,
            retries=3,
        )
        cands = parse_candidates_json(raw)
        teacher_candidate_count += len(cands)

        base_local_diff = local_difficulty_after(question, base_steps, proxy_answer, target_idx)

        all_eval_infos.append({
            "target_idx": target_idx,
            "target_1based": target_idx + 1,
            "target_R": target.get("R"),
            "teacher_model": actual_model,
            "raw_preview": raw[:320],
            "parsed_candidate_count": len(cands),
        })

        for cand in cands:
            edited_steps = apply_candidate(base_steps, target_idx, cand, args.max_total_steps)
            ok, pre_reason = prefilter_candidate(base_steps, target_idx, cand, edited_steps, args.max_total_steps)

            eval_info = {
                "target_idx": target_idx,
                "target_1based": target_idx + 1,
                "cand_type": cand.get("type"),
                "cand_steps": cand.get("new_steps", []),
                "prefilter_pass": ok,
                "prefilter_reason": pre_reason,
                "rationale": cand.get("rationale", ""),
            }

            if not ok:
                all_eval_infos.append(eval_info)
                continue

            Q, qmeta = candidate_Q_score(
                question,
                base_steps,
                edited_steps,
                target_idx,
                cand,
                proxy_answer,
                base_ans_ppl,
                base_local_diff,
            )
            eval_info.update(qmeta)
            eval_info["Q"] = Q

            A = qmeta["Q_terms"]["A_answer_recoverability"]
            G = qmeta["Q_terms"]["G_learnability_gain"]
            F = qmeta["Q_terms"]["F_structural_fidelity"]
            C = qmeta["Q_terms"]["C_edit_cost"]

            strong_pass = Q >= args.min_q and A >= args.min_A and F >= args.min_F and C <= args.max_C
            backup_pass = Q >= args.backup_min_q and A >= args.backup_min_A and F >= args.backup_min_F and C <= args.backup_max_C

            eval_info["strong_pass"] = strong_pass
            eval_info["backup_pass"] = backup_pass
            all_eval_infos.append(eval_info)

            if strong_pass:
                main_valid_count += 1
                valid.append(("main", Q, cand, edited_steps, qmeta, target_idx))
            elif backup_pass:
                backup_valid_count += 1
                valid.append(("backup", Q, cand, edited_steps, qmeta, target_idx))

    if valid:
        # Prefer main valid over backup, then Q.
        valid.sort(key=lambda x: (1 if x[0] == "main" else 0, x[1]), reverse=True)
        tier, best_Q, best_cand, final_steps, best_meta, chosen_target_idx = valid[0]
        changed = True
        reason = f"best_{tier}_candidate"
        chosen_type = best_cand.get("type")
        chosen_steps = best_cand.get("new_steps", [])
    else:
        final_steps = base_steps
        changed = False
        reason = "no_valid_candidate"
        chosen_type = "keep"
        chosen_steps = []
        best_Q = None
        best_meta = {}
        chosen_target_idx = int(top_targets[0]["idx"])

    fixed_cot = join_steps(final_steps)

    local_start = max(0, chosen_target_idx - 2)
    local_end = min(len(base_steps), chosen_target_idx + 3)

    debug = {
        "version": "v10_gapaware_controller_v3",
        "changed": changed,
        "reason": reason,
        "chosen_candidate_type": chosen_type,
        "chosen_steps": chosen_steps,
        "chosen_score": best_Q,
        "chosen_meta": best_meta,
        "chosen_target_idx": chosen_target_idx,
        "chosen_target_1based": chosen_target_idx + 1,
        "chosen_target_text": base_steps[chosen_target_idx] if 0 <= chosen_target_idx < len(base_steps) else "",
        "base_n_steps": len(base_steps),
        "final_n_steps": len(final_steps),
        "base_words": len(re.findall(r"\S+", join_steps(base_steps))),
        "final_words": len(re.findall(r"\S+", fixed_cot)),
        "proxy_answer": proxy_answer,
        "target_meta": target_meta,
        "top_targets": [
            {k: t.get(k) for k in ["idx", "step_1based", "R", "O", "D", "S", "O_raw", "D_raw", "S_raw", "text"]}
            for t in top_targets
        ],
        "teacher_candidate_count": teacher_candidate_count,
        "main_valid_count": main_valid_count,
        "backup_valid_count": backup_valid_count,
        "candidate_eval_infos": all_eval_infos,
        "local_before": join_steps(base_steps[local_start:local_end]),
        "changed_region": join_steps(chosen_steps),
        "local_after": join_steps(final_steps[max(0, chosen_target_idx - 2): min(len(final_steps), chosen_target_idx + 4)]),
    }

    return build_train_record(item, fixed_cot, debug)


def init_student(args: argparse.Namespace) -> None:
    global STUDENT
    if not args.student_model_path:
        print("[WARN] no --student_model_path, will use heuristic-only target/scoring.")
        STUDENT = None
        return
    if StudentScorer is None or StudentCfg is None:
        print("[WARN] cannot import StudentScorer/StudentCfg, will use heuristic-only target/scoring.")
        STUDENT = None
        return

    cfg = StudentCfg(
        model_path=args.student_model_path,
        device=args.student_device,
        dtype=args.student_dtype,
        max_source_len=args.student_max_source_len,
        max_target_len=args.student_max_target_len,
    )
    STUDENT = StudentScorer(cfg)
    print(f"[INFO] Loaded student scorer from {args.student_model_path} on {args.student_device}, dtype={args.student_dtype}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input_jsonl", type=str, required=True)
    parser.add_argument("--output_jsonl", type=str, required=True)
    parser.add_argument("--max_samples", type=int, default=-1)

    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--fallback_model", type=str, default="")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_tokens", type=int, default=1400)

    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--flush_every", type=int, default=10)

    parser.add_argument("--student_model_path", type=str, default="")
    parser.add_argument("--student_device", type=str, default="cuda")
    parser.add_argument("--student_dtype", type=str, default="float16")
    parser.add_argument("--student_max_source_len", type=int, default=1024)
    parser.add_argument("--student_max_target_len", type=int, default=128)

    parser.add_argument("--target_topk", type=int, default=3)
    parser.add_argument("--split_max_steps", type=int, default=14)
    parser.add_argument("--max_total_steps", type=int, default=20)
    parser.add_argument("--cons_samples", type=int, default=0)

    # Strong and backup thresholds. Defaults are deliberately not too strict to avoid all-keep collapse.
    parser.add_argument("--min_q", type=float, default=0.34)
    parser.add_argument("--min_A", type=float, default=0.55)
    parser.add_argument("--min_F", type=float, default=0.45)
    parser.add_argument("--max_C", type=float, default=0.82)

    parser.add_argument("--backup_min_q", type=float, default=0.26)
    parser.add_argument("--backup_min_A", type=float, default=0.45)
    parser.add_argument("--backup_min_F", type=float, default=0.35)
    parser.add_argument("--backup_max_C", type=float, default=0.90)

    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output_jsonl), exist_ok=True)

    rows = load_jsonl(args.input_jsonl)
    if args.max_samples is not None and args.max_samples > 0:
        rows = rows[: args.max_samples]

    done_ids = read_done_ids(args.output_jsonl)
    pending = [x for x in rows if str(x.get("sample_id", "")).strip() not in done_ids]

    print(f"[INFO] Loaded rows: {len(rows)}")
    print(f"[INFO] Already done: {len(done_ids)}")
    print(f"[INFO] Pending: {len(pending)}")
    print(f"[INFO] num_workers={args.num_workers}")
    print(f"[INFO] output={args.output_jsonl}")

    init_student(args)

    buffer: List[Dict[str, Any]] = []

    def flush():
        nonlocal buffer
        if buffer:
            append_jsonl(args.output_jsonl, buffer)
            print(f"[INFO] flushed {len(buffer)} rows")
            buffer = []

    if args.num_workers <= 1:
        pbar = tqdm(total=len(pending), desc="v10 gapaware controller v3")
        for item in pending:
            sid = str(item.get("sample_id", "")).strip()
            try:
                out = process_one(item, args)
                buffer.append(out)
                dbg = out.get("fix_debug", {})
                print(
                    f"[ONE] sid={sid} changed={dbg.get('changed')} "
                    f"type={dbg.get('chosen_candidate_type')} "
                    f"reason={dbg.get('reason')} "
                    f"tcand={dbg.get('teacher_candidate_count')} "
                    f"main={dbg.get('main_valid_count')} backup={dbg.get('backup_valid_count')} "
                    f"Q={dbg.get('chosen_score')}"
                )
                if len(buffer) >= args.flush_every:
                    flush()
            except Exception as e:
                print(f"[ERROR] sample_id={sid} failed: {repr(e)}")
            pbar.update(1)
        pbar.close()
    else:
        # Multi-worker is supported, but using one GPU student scorer is usually safer with num_workers=1.
        with ThreadPoolExecutor(max_workers=args.num_workers) as ex:
            futures = {ex.submit(process_one, item, args): item for item in pending}
            pbar = tqdm(total=len(pending), desc="v10 gapaware controller v3")
            for fut in as_completed(futures):
                item = futures[fut]
                sid = str(item.get("sample_id", "")).strip()
                try:
                    out = fut.result()
                    buffer.append(out)
                    if len(buffer) >= args.flush_every:
                        flush()
                except Exception as e:
                    print(f"[ERROR] sample_id={sid} failed: {repr(e)}")
                pbar.update(1)
            pbar.close()

    flush()
    print(f"[DONE] Saved to: {args.output_jsonl}")


if __name__ == "__main__":
    main()
