#gap_repro/fix_existing_cot_local_step_v9_student_signal_candidate_gate.py
# -*- coding: utf-8 -*-
"""
gap_repro/fix_existing_cot_local_step_v9_student_signal_candidate_gate.py

V9 revised:
- Based on v3 local editing, v6 student-signal target selection, and v7 multi-candidate selection.
- Important change compared with the too-conservative teacher-decide version:
  the teacher is asked to GENERATE useful local candidates for high-risk target steps,
  but the script decides whether to accept them with deterministic gates.
- Default accepted operators: step_split and bridge_insert.
- local_correct can be enabled, but is off by default for safety.
"""

import argparse
import json
import math
import os
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Tuple

from tqdm import tqdm
from llm_api import call_llm

from src.student_scorer import StudentScorer, StudentCfg
from src.step_metrics import analyze_steps_with_student


SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."

STUDENT = None
STUDENT_LOCK = threading.Lock()


# -----------------------------
# IO
# -----------------------------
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


# -----------------------------
# Text utils
# -----------------------------
def normalize_text(s: str) -> str:
    s = (s or "").replace("\r", "\n").strip()
    s = re.sub(r"[ \t]+\n", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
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


def join_steps(steps: List[str]) -> str:
    return "\n".join([normalize_text(x) for x in steps if normalize_text(x)]).strip()


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text or ""))


def has_boxed(text: str) -> bool:
    return bool(re.search(r"\\boxed\s*\{", text or ""))


def extract_last_boxed(text: str) -> str:
    if not text:
        return ""
    ms = re.findall(r"\\boxed\s*\{([\s\S]*?)\}", text)
    return ms[-1].strip() if ms else ""


def extract_proxy_final_answer(existing_cot: str) -> str:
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


def count_math_anchors(text: str) -> int:
    if not text:
        return 0
    score = 0
    score += len(re.findall(r"\\[A-Za-z]+", text))
    score += len(re.findall(r"-?\d+(?:\.\d+)?", text))
    score += text.count("=")
    score += text.count("\\frac")
    score += text.count("\\sqrt")
    score += text.count("^")
    score += len(re.findall(r"\\binom|\\log|\\sin|\\cos|\\tan|\\mod|\\equiv", text))
    return score


def extract_anchor_tokens(text: str) -> List[str]:
    if not text:
        return []
    toks = []
    toks += re.findall(r"\\[A-Za-z]+", text)
    toks += re.findall(r"-?\d+(?:\.\d+)?", text)
    toks += re.findall(r"\b[a-zA-Z]\b", text)
    toks += re.findall(r"[A-Za-z]_\{?[A-Za-z0-9]+\}?", text)
    if "=" in text:
        toks.append("=")
    for x in ["\\frac", "\\sqrt", "\\binom", "\\log", "\\mod", "\\equiv"]:
        if x in text:
            toks.append(x)
    return toks


def local_anchor_overlap(a: str, b: str) -> float:
    aa = set(extract_anchor_tokens(a))
    bb = set(extract_anchor_tokens(b))
    if not aa:
        return 1.0
    return len(aa & bb) / max(1, len(aa))


def text_sim(a: str, b: str) -> float:
    aa = re.sub(r"\s+", " ", (a or "").lower()).strip()
    bb = re.sub(r"\s+", " ", (b or "").lower()).strip()
    if not aa or not bb:
        return 0.0
    return SequenceMatcher(None, aa, bb).ratio()


def strip_step_prefix(s: str) -> str:
    s = normalize_text(s)
    s = re.sub(r"^[-*]\s*", "", s)
    s = re.sub(r"^(?:#+\s*)?(?:Step\s*)?\d+(?:\.\d+)?[.)：:]\s*", "", s, flags=re.I)
    return s.strip()


def split_steps(text: str, split_max_steps: int = 12) -> List[str]:
    """
    Conservative logical splitter:
    - Prefer headings/numbered sections as steps.
    - Keep display math with neighboring explanation.
    - Do not split every bullet/formula line.
    """
    text = normalize_text(text)
    if not text:
        return []

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return [text]

    chunks = []
    cur = []
    in_display = False

    def flush():
        nonlocal cur
        if cur:
            chunks.append(normalize_text("\n".join(cur)))
            cur = []

    for ln in lines:
        # Track display math blocks and attach them to current chunk.
        open_count = ln.count("\\[") + ln.count("$$")
        close_count = ln.count("\\]") + ln.count("$$")
        if open_count > close_count:
            in_display = True
        if close_count >= open_count and in_display:
            cur.append(ln)
            in_display = False
            continue

        is_heading = bool(re.match(r"^(?:#{1,4}\s*)?(?:Step\s*)?\d+(?:\.\d+)?[.)：:]\s+", ln, flags=re.I))
        is_md_heading = bool(re.match(r"^#{1,4}\s+", ln))
        is_final = bool(re.search(r"\\boxed|final answer|therefore the answer|thus the answer", ln, flags=re.I))

        if (is_heading or is_md_heading or is_final) and cur and not in_display:
            flush()
            cur.append(ln)
        else:
            cur.append(ln)

    flush()

    # If headings did not split enough, split by strong paragraph markers.
    if len(chunks) < 4:
        paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        if len(paras) >= 4:
            chunks = paras

    # If still too few and text is long, split on strong sentence transitions, but not too aggressively.
    if len(chunks) < 4 and word_count(text) > 180:
        sents = re.split(
            r"(?<=[.!?。])\s+(?=(?:Next|Now|Thus|Therefore|Hence|Since|Then|Finally|We|The|This|To)\b)",
            text,
        )
        sents = [normalize_text(x) for x in sents if normalize_text(x)]
        grouped = []
        buf = []
        for s in sents:
            buf.append(s)
            if word_count(" ".join(buf)) >= 45:
                grouped.append(normalize_text(" ".join(buf)))
                buf = []
        if buf:
            grouped.append(normalize_text(" ".join(buf)))
        if len(grouped) >= 4:
            chunks = grouped

    # If too many, merge adjacent small chunks until around split_max_steps.
    cleaned = [strip_step_prefix(c) for c in chunks if strip_step_prefix(c)]
    if len(cleaned) > max(4, split_max_steps):
        merged = []
        buf = []
        for c in cleaned:
            buf.append(c)
            # merge short chunks, but flush around logical size or final answers
            if word_count(" ".join(buf)) >= 55 or has_boxed(c) or re.search(r"final answer", c, flags=re.I):
                merged.append(normalize_text("\n".join(buf)))
                buf = []
        if buf:
            merged.append(normalize_text("\n".join(buf)))
        cleaned = merged

    return cleaned if cleaned else [text]


def is_finalish_step(step: str) -> bool:
    low = (step or "").lower()
    if has_boxed(step):
        return True
    return any(x in low for x in [
        "final answer", "the answer is", "therefore the answer",
        "thus the answer", "hence the answer", "so the answer",
        "boxed", "\\boxed"
    ])


def is_bad_latex_or_format(text: str) -> bool:
    if not text:
        return True
    t = text
    # empty display math
    if re.search(r"\\\[\s*\\\]", t) or re.search(r"\$\$\s*\$\$", t):
        return True
    # common JSON/backslash corruption
    bad_patterns = [
        r"(?<![A-Za-z])imes\b",     # \times -> imes
        r"(?<![A-Za-z])rac\s*\{",  # \frac -> rac{
        r"\\x0c", r"\x0c",
        r"\\\s+\d+\s+\\",          # \ 4 \
        r"\\left(?![({\[])",       # broken \left
        r"\\right(?![)}\]])",
    ]
    if any(re.search(p, t) for p in bad_patterns):
        return True
    if t.count("\\[") != t.count("\\]"):
        return True
    if t.count("$$") % 2 != 0:
        return True
    if t.count("{") + 3 < t.count("}") or t.count("}") + 3 < t.count("{"):
        return True
    # broken markdown fragments
    if re.search(r"\*{1,2}[A-Za-z].*\*{2,}", t) and not re.search(r"\*\*[^*]+\*\*", t):
        return True
    return False


def is_low_value_sentence(text: str) -> bool:
    low = re.sub(r"\s+", " ", (text or "").lower()).strip()
    if not low:
        return True

    generic = [
        "this gives us the equation in standard form",
        "we will follow these steps",
        "now we can proceed",
        "next we will calculate",
        "now calculate",
        "this leads to a more manageable expression",
        "thus we have the segments defined",
        "we can set up the equation",
        "we will solve this equation",
        "next, we will evaluate",
    ]
    if any(g in low for g in generic):
        return True

    # A bridge that only announces work without adding math is weak.
    if word_count(text) <= 12 and re.search(r"^(next|now|then|thus|therefore|we will|we can)\b", low):
        if not re.search(r"-?\d|=|\\[A-Za-z]|\b[a-zA-Z]\s*=", text):
            return True
    return False


def candidate_duplicates_context(cand_text: str, context_steps: List[str], threshold: float = 0.78) -> bool:
    ct = normalize_text(cand_text)
    if not ct:
        return True
    for s in context_steps:
        if not s:
            continue
        if text_sim(ct, s) >= threshold:
            return True
        # also reject if candidate is mostly contained in nearby step or vice versa
        a = re.sub(r"\s+", " ", ct.lower())
        b = re.sub(r"\s+", " ", s.lower())
        if len(a) > 30 and (a in b or b in a) and min(len(a), len(b)) / max(len(a), len(b)) > 0.45:
            return True
    return False


def safe_insert_position(steps: List[str], idx: int) -> bool:
    if idx < 0 or idx >= len(steps):
        return False
    cur = steps[idx]
    nxt = steps[idx + 1] if idx + 1 < len(steps) else ""
    if is_finalish_step(cur) or is_finalish_step(nxt):
        return False
    if cur.count("\\[") > cur.count("\\]") or cur.count("$$") % 2 != 0:
        return False
    # avoid inserting after a pure intro to a display formula
    if cur.rstrip().endswith(":") and re.match(r"^\s*(\\\[|\$\$|\\begin)", nxt):
        return False
    return True


# -----------------------------
# Student scorer / target selection
# -----------------------------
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


def safe_float(x, default=0.0) -> float:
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
    vals = [safe_float(v) for v in vals]
    mn, mx = min(vals), max(vals)
    if abs(mx - mn) < 1e-12:
        return [0.0 for _ in vals]
    return [(v - mn) / (mx - mn) for v in vals]


def v3_heuristic_score(step: str, idx: int, n: int) -> float:
    words = word_count(step)
    anchors = count_math_anchors(step)
    low = step.lower()

    score = 0.0
    score += min(words / 45.0, 2.0)
    if anchors >= 3:
        score += 0.9
    if "=" in step:
        score += 0.55
    if re.search(r"therefore|thus|hence|so|it follows|which gives|this gives|substituting|rearranging", low):
        score += 0.65
    if re.search(r"obviously|clearly|directly|immediately", low):
        score += 0.8
    score += 0.45 * (idx / max(1, n - 1))

    if idx >= n - 1:
        score -= 4.0
    if idx >= n - 2:
        score -= 1.4
    if is_finalish_step(step):
        score -= 4.0
    if words < 10:
        score -= 0.8
    return score


def choose_targets(
    student: StudentScorer,
    question: str,
    steps: List[str],
    proxy_answer: str,
    topk: int,
    cons_samples: int = 0,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    n = len(steps)
    if n == 0:
        return [], []

    try:
        with STUDENT_LOCK:
            infos = analyze_steps_with_student(student, question, steps, proxy_answer, cons_samples=int(cons_samples))
    except Exception:
        infos = [{} for _ in steps]

    if not infos or len(infos) != len(steps):
        infos = [{} for _ in steps]

    heur_raw, risk_raw, key_raw = [], [], []
    for i, s in enumerate(steps):
        info = infos[i] if i < len(infos) else {}
        step_ppl = safe_float(info.get("step_ppl", 1.0), 1.0)
        step_entropy = safe_float(info.get("step_entropy", 0.0), 0.0)
        step_margin = safe_float(info.get("step_margin", 0.0), 0.0)
        jump_score = safe_float(info.get("jump_score", 0.0), 0.0)
        delta_ans_ppl = max(0.0, safe_float(info.get("delta_ans_ppl", 0.0), 0.0))

        risk = (
            0.42 * math.log(max(1.0, step_ppl))
            + 0.34 * step_entropy
            + 0.22 * jump_score
            - 0.12 * step_margin
            + 0.08 * math.log(max(1, word_count(s)))
        )
        key = 0.55 * delta_ans_ppl
        if count_math_anchors(s) >= 3:
            key += 0.2
        if "=" in s:
            key += 0.15

        heur_raw.append(v3_heuristic_score(s, i, n))
        risk_raw.append(risk)
        key_raw.append(key)

    heur = minmax(heur_raw)
    risk = minmax(risk_raw)
    key = minmax(key_raw)

    targets = []
    all_debug = []
    for i, s in enumerate(steps):
        info = infos[i] if i < len(infos) else {}
        score = 0.58 * risk[i] + 0.48 * heur[i] + 0.42 * key[i]

        blocked_reason = ""
        if is_finalish_step(s):
            blocked_reason = "finalish"
        elif i >= n - 1:
            blocked_reason = "last_step"
        elif word_count(s) < 8:
            blocked_reason = "too_short"

        item = {
            "idx": i,
            "score": float(score),
            "heur": float(heur[i]),
            "risk": float(risk[i]),
            "key": float(key[i]),
            "step_info": info,
            "blocked_reason": blocked_reason,
            "words": word_count(s),
            "anchors": count_math_anchors(s),
        }
        all_debug.append(item)
        if not blocked_reason:
            targets.append(item)

    targets.sort(key=lambda x: x["score"], reverse=True)
    return targets[: max(1, topk)], all_debug


# -----------------------------
# Teacher prompt and parsing
# -----------------------------
def build_feedback(target: Dict[str, Any]) -> str:
    info = target.get("step_info", {}) or {}
    return (
        f'- step_ppl={safe_float(info.get("step_ppl", 0.0), 0.0):.4f}\n'
        f'- step_entropy={safe_float(info.get("step_entropy", 0.0), 0.0):.4f}\n'
        f'- step_margin={safe_float(info.get("step_margin", 0.0), 0.0):.4f}\n'
        f'- delta_ans_ppl={safe_float(info.get("delta_ans_ppl", 0.0), 0.0):.4f}\n'
        f'- jump_score={safe_float(info.get("jump_score", 0.0), 0.0):.4f}\n'
        'These signals mark a local step that may be hard for a smaller student model. '
        'Edit only if you can make the reasoning more executable, not just more verbose.'
    )


def build_prompt(question: str, steps: List[str], target_idx: int, feedback: str) -> str:
    # Provide full solution for context, but make local context more important.
    step_block = "\n".join([f"Step {i+1}: {s}" for i, s in enumerate(steps)])
    target_step = steps[target_idx]
    prev_text = "\n".join([f"Step {i+1}: {steps[i]}" for i in range(max(0, target_idx - 2), target_idx)])
    next_text = "\n".join([f"Step {i+1}: {steps[i]}" for i in range(target_idx + 1, min(len(steps), target_idx + 3))])
    if not prev_text.strip():
        prev_text = "(empty)"
    if not next_text.strip():
        next_text = "(empty)"

    return f"""
You are improving ONE local step of an existing math chain-of-thought for student-model SFT.

The goal is NOT to make the solution longer.
The goal is to fix a local hidden jump if there is one.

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

Return JSON only:
{{
  "candidates": [
    {{
      "type": "step_split",
      "new_steps": ["first short step", "second short step"],
      "why": "what hidden jump this fixes"
    }},
    {{
      "type": "bridge_insert",
      "new_steps": ["one bridge step to insert AFTER the target step"],
      "why": "what missing bridge this adds"
    }},
    {{
      "type": "local_correct",
      "new_steps": ["one corrected local replacement"],
      "why": "what local error or unclear expression this fixes"
    }}
  ]
}}

Rules:
- Produce 2 to 3 real candidates if possible.
- Do NOT produce generic planning sentences such as "we will solve this equation" or "this gives the standard form".
- Do NOT repeat the next step.
- Do NOT rewrite the whole solution.
- Do NOT edit the final answer.
- Preserve all important equations, variables, numbers, and final boxed answer.
- For step_split, split a dense target step into two executable steps; do not merely cut a sentence in half.
- For bridge_insert, add a missing intermediate mathematical relation; it should connect target and next step.
- For local_correct, only use it if there is a local mathematical or notation issue.
- Keep candidates concise but mathematically explicit.
""".strip()


def teacher_generate(prompt: str, model: str, fallback_model: str, temperature: float, top_p: float, max_tokens: int, retries: int = 3) -> Tuple[str, str]:
    last_err = None
    models = [model] + ([fallback_model] if fallback_model and fallback_model != model else [])
    for k in range(retries):
        for mm in models:
            try:
                out = call_llm(prompt=prompt, model=mm, temp=temperature, top_p=top_p, max_tokens=max_tokens, clean_md=False)
                out = normalize_text(out)
                if out:
                    return out, mm
            except Exception as e:
                last_err = e
        time.sleep(0.8 * (k + 1))
    if last_err:
        raise last_err
    return "", model


def extract_json_object(raw: str) -> Optional[Dict[str, Any]]:
    txt = (raw or "").strip()
    if not txt:
        return None
    m = re.search(r"\{[\s\S]*\}", txt)
    if m:
        txt = m.group(0)
    try:
        obj = json.loads(txt)
        if isinstance(obj, dict):
            return obj
    except Exception:
        return None
    return None


def clean_candidate_step(s: str, max_words: int = 55) -> str:
    s = normalize_text(str(s))
    s = re.sub(r"^Step\s*\d+\s*[:.]\s*", "", s, flags=re.I).strip()
    # Strip markdown bullets but preserve math.
    s = re.sub(r"^[-*]\s+", "", s).strip()
    ws = re.findall(r"\S+", s)
    if len(ws) > max_words:
        s = " ".join(ws[:max_words])
    return normalize_text(s)


def parse_candidates(raw: str, allow_local_correct: bool = False) -> Tuple[List[Dict[str, Any]], str]:
    obj = extract_json_object(raw)
    if obj is None:
        return [], "bad_json"

    raw_cands = obj.get("candidates", [])
    if isinstance(raw_cands, dict):
        raw_cands = [raw_cands]
    if not isinstance(raw_cands, list):
        return [], "bad_candidates"

    allowed = {"step_split", "bridge_insert"}
    if allow_local_correct:
        allowed.add("local_correct")

    out = []
    for c in raw_cands:
        if not isinstance(c, dict):
            continue
        typ = str(c.get("type", "")).strip()
        if typ not in allowed:
            continue
        ns = c.get("new_steps", [])
        if isinstance(ns, str):
            ns = [ns]
        if not isinstance(ns, list):
            continue
        steps = [clean_candidate_step(x) for x in ns]
        steps = [x for x in steps if x]

        if typ == "step_split":
            if len(steps) >= 2:
                out.append({"type": typ, "new_steps": steps[:2], "why": str(c.get("why", ""))[:240]})
        else:
            if len(steps) >= 1:
                out.append({"type": typ, "new_steps": [steps[0]], "why": str(c.get("why", ""))[:240]})
    return out, "ok"


# -----------------------------
# Candidate gate / apply
# -----------------------------
def apply_candidate(base_steps: List[str], target_idx: int, cand: Dict[str, Any]) -> List[str]:
    typ = cand.get("type", "")
    new_units = [normalize_text(x) for x in cand.get("new_steps", []) if normalize_text(x)]
    if not new_units:
        return base_steps[:]
    if typ == "bridge_insert":
        return base_steps[:target_idx + 1] + new_units + base_steps[target_idx + 1:]
    if typ in {"step_split", "local_correct"}:
        return base_steps[:target_idx] + new_units + base_steps[target_idx + 1:]
    return base_steps[:]


def gate_candidate(base_steps: List[str], target_idx: int, cand: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
    typ = cand.get("type", "")
    cand_steps = cand.get("new_steps", []) or []
    cand_text = join_steps(cand_steps)
    target = base_steps[target_idx]
    prev_step = base_steps[target_idx - 1] if target_idx > 0 else ""
    next_step = base_steps[target_idx + 1] if target_idx + 1 < len(base_steps) else ""

    meta = {
        "target_words": word_count(target),
        "cand_words": word_count(cand_text),
        "overlap": local_anchor_overlap(target, cand_text),
        "sim_target": text_sim(cand_text, target),
        "sim_next": text_sim(cand_text, next_step),
        "sim_prev": text_sim(cand_text, prev_step),
        "has_anchor": bool(re.search(r"-?\d|=|\\[A-Za-z]|\b[a-zA-Z]\s*=", cand_text)),
    }

    if not cand_steps or not cand_text:
        return False, "empty_candidate", meta
    if is_bad_latex_or_format(cand_text):
        return False, "bad_latex_or_format", meta
    if any(is_low_value_sentence(x) for x in cand_steps):
        return False, "low_value_sentence", meta
    if is_finalish_step(target) or is_finalish_step(next_step):
        return False, "near_final_answer", meta
    if has_boxed(cand_text):
        return False, "candidate_mentions_boxed", meta
    if candidate_duplicates_context(cand_text, [prev_step, target, next_step], threshold=0.80):
        return False, "duplicates_context", meta

    # Global preservation check after applying.
    edited = apply_candidate(base_steps, target_idx, cand)
    base_text = join_steps(base_steps)
    edited_text = join_steps(edited)

    if not edited_text.strip():
        return False, "blank_edited", meta
    if has_boxed(base_text) and not has_boxed(edited_text):
        return False, "lost_boxed", meta
    base_words = word_count(base_text)
    edited_words = word_count(edited_text)
    if edited_words > max(int(base_words * 1.16), base_words + 45):
        return False, "too_long_global", meta
    if edited_words < int(base_words * 0.88):
        return False, "too_short_global", meta
    if len(edited) > len(base_steps) + 2:
        return False, "too_many_added_steps", meta

    if typ == "step_split":
        if len(cand_steps) != 2:
            return False, "bad_step_split_count", meta
        w1, w2 = word_count(cand_steps[0]), word_count(cand_steps[1])
        if w1 < 5 or w2 < 5:
            return False, "split_part_too_short", meta
        # Only split if original target is actually dense or mathematical.
        if word_count(target) < 22 and count_math_anchors(target) < 3:
            return False, "target_not_dense_enough_for_split", meta
        if meta["overlap"] < 0.38 and count_math_anchors(target) >= 2:
            return False, "lost_target_anchors", meta
        # Reject pure sentence cutting that adds no executable detail.
        if meta["sim_target"] > 0.93 and not re.search(r"=|\\frac|\\sqrt|\\binom|\\log|\\mod|\\equiv|because|since|therefore|so that", cand_text, flags=re.I):
            return False, "mechanical_split", meta
        # Reject overly inflated split.
        if word_count(cand_text) > max(int(word_count(target) * 1.55), word_count(target) + 28):
            return False, "split_too_verbose", meta

    elif typ == "bridge_insert":
        if len(cand_steps) != 1:
            return False, "bad_bridge_count", meta
        if not safe_insert_position(base_steps, target_idx):
            return False, "unsafe_insert_position", meta
        if word_count(cand_text) < 8 or word_count(cand_text) > 42:
            return False, "bad_bridge_length", meta
        if not meta["has_anchor"]:
            return False, "bridge_no_math_anchor", meta
        # Bridge should connect target/next, not merely repeat.
        next_overlap = local_anchor_overlap(next_step, cand_text) if next_step else 0.0
        target_overlap = local_anchor_overlap(target, cand_text)
        meta["next_overlap"] = next_overlap
        meta["target_overlap"] = target_overlap
        if max(next_overlap, target_overlap) < 0.20:
            return False, "bridge_not_connected", meta
        if meta["sim_next"] > 0.58 or meta["sim_target"] > 0.72:
            return False, "bridge_repeats_context", meta
        if re.match(r"^(next|now|then),?\s+we\s+(will|can|need to)\b", cand_text.lower()) and word_count(cand_text) < 18:
            return False, "generic_bridge", meta

    elif typ == "local_correct":
        # Very conservative if enabled.
        if word_count(target) > 65 and word_count(cand_text) < int(0.72 * word_count(target)):
            return False, "destructive_replacement", meta
        if meta["overlap"] < 0.55:
            return False, "local_correct_low_overlap", meta
    else:
        return False, "unknown_type", meta

    return True, "ok", meta


def candidate_score(target: Dict[str, Any], cand: Dict[str, Any], meta: Dict[str, Any]) -> float:
    typ = cand.get("type", "")
    score = 0.45 * float(target.get("score", 0.0))
    score += 0.34 if typ == "step_split" else 0.26 if typ == "bridge_insert" else 0.20
    score += 0.25 * min(1.0, float(meta.get("overlap", 0.0)))
    if meta.get("has_anchor"):
        score += 0.12
    # prefer non-duplicate, concise candidates
    score += 0.10 * (1.0 - min(1.0, float(meta.get("sim_next", 0.0))))
    score += 0.08 * (1.0 - min(1.0, float(meta.get("sim_target", 0.0))))
    return float(score)


# -----------------------------
# Main process
# -----------------------------
def build_train_record(item: Dict, fixed_cot: str, debug_info: Dict) -> Dict:
    q = str(item.get("question", "")).strip()
    text = (
        "<|im_start|>system\n"
        f"{SYSTEM_PROMPT}<|im_end|>\n"
        "<|im_start|>user\n"
        f"Question: {q}<|im_end|>\n"
        "<|im_start|>assistant\n"
        f"Answer: {fixed_cot}"
    )
    return {
        "sample_id": item.get("sample_id", ""),
        "orig_idx": item.get("orig_idx", -1),
        "text": text,
        "question": q,
        "answer": fixed_cot,
        "data_source": item.get("data_source", ""),
        "ability": item.get("ability", ""),
        "extra_info": item.get("extra_info", {}),
        "fix_debug": debug_info,
    }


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
    cons_samples: int,
    allow_local_correct: bool,
) -> Dict:
    q = str(item.get("question", "")).strip()
    existing_cot = extract_existing_cot(item)

    if not q or not existing_cot:
        raise ValueError("missing question or existing cot")

    base_steps = split_steps(existing_cot, split_max_steps=split_max_steps)
    if len(base_steps) < 3:
        # fallback: no teacher call, keep original
        fixed_cot = join_steps(base_steps) if base_steps else existing_cot
        return build_train_record(item, fixed_cot, {
            "version": "v9_student_signal_candidate_gate",
            "changed": False,
            "fallback": True,
            "reason": "too_few_steps_after_split",
            "base_n_steps": len(base_steps),
            "final_n_steps": len(base_steps),
            "base_words": word_count(fixed_cot),
            "final_words": word_count(fixed_cot),
        })

    proxy_answer = extract_proxy_final_answer(existing_cot)
    student = get_student(student_model_path, student_device, student_dtype, student_max_source_len, student_max_target_len)
    targets, target_all_debug = choose_targets(student, q, base_steps, proxy_answer, topk=target_topk, cons_samples=cons_samples)

    valid = []
    eval_infos = []
    actual_models = []

    for target in targets:
        target_idx = int(target["idx"])
        prompt = build_prompt(q, base_steps, target_idx, build_feedback(target))
        raw, actual_model = teacher_generate(prompt, model, fallback_model, temperature, top_p, max_tokens)
        actual_models.append(actual_model)

        cands, parse_reason = parse_candidates(raw, allow_local_correct=allow_local_correct)
        eval_infos.append({
            "target_idx": target_idx,
            "target_1based": target_idx + 1,
            "target_score": float(target.get("score", 0.0)),
            "target_words": word_count(base_steps[target_idx]),
            "parse_reason": parse_reason,
            "raw_preview": raw[:300],
            "n_candidates": len(cands),
        })

        for cand in cands:
            ok, reason, meta = gate_candidate(base_steps, target_idx, cand)
            sc = candidate_score(target, cand, meta) if ok else -1.0
            info = {
                "target_idx": target_idx,
                "target_1based": target_idx + 1,
                "cand_type": cand.get("type"),
                "cand_steps": cand.get("new_steps"),
                "gate_ok": ok,
                "gate_reason": reason,
                "score": sc,
                "meta": meta,
            }
            eval_infos.append(info)
            if ok:
                valid.append((sc, target_idx, cand, meta))

    if valid:
        valid.sort(key=lambda x: x[0], reverse=True)
        best_score, chosen_target_idx, best_cand, best_meta = valid[0]
        final_steps = apply_candidate(base_steps, chosen_target_idx, best_cand)
        changed = join_steps(final_steps) != join_steps(base_steps)
        chosen_type = best_cand.get("type", "keep")
        chosen_steps = best_cand.get("new_steps", [])
        reason = "best_valid_v9_candidate"
    else:
        final_steps = base_steps
        changed = False
        chosen_type = "keep"
        chosen_steps = []
        chosen_target_idx = int(targets[0]["idx"]) if targets else -1
        best_score = None
        best_meta = {}
        reason = "no_valid_candidate_keep_original"

    fixed_cot = join_steps(final_steps)
    base_text = join_steps(base_steps)

    debug = {
        "version": "v9_student_signal_candidate_gate",
        "requested_fix_model": model,
        "actual_fix_models": actual_models,
        "chosen_target_idx": chosen_target_idx,
        "chosen_target_1based": chosen_target_idx + 1 if chosen_target_idx >= 0 else -1,
        "chosen_candidate_type": chosen_type,
        "chosen_candidate_steps": chosen_steps,
        "chosen_score": best_score,
        "chosen_meta": best_meta,
        "changed": bool(changed),
        "fallback": not bool(changed),
        "reason": reason,
        "proxy_answer": proxy_answer,
        "base_n_steps": len(base_steps),
        "final_n_steps": len(final_steps),
        "base_words": word_count(base_text),
        "final_words": word_count(fixed_cot),
        "target_all_debug": target_all_debug,
        "candidate_eval_infos": eval_infos,
    }
    return build_train_record(item, fixed_cot, debug)


# -----------------------------
# CLI
# -----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_jsonl", type=str, default="/data/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_final.jsonl")
    parser.add_argument("--output_jsonl", type=str, default="/data/xzh/gap_repro/data/srft_openr1_math_46k_fixed100_gpt4omini_cot_v9_student_signal_candidate_gate.jsonl")
    parser.add_argument("--max_samples", type=int, default=100)

    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--fallback_model", type=str, default="")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_tokens", type=int, default=650)
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--flush_every", type=int, default=10)

    parser.add_argument("--student_model_path", type=str, default="/data/xzh/models/Qwen2.5-Math-1.5B")
    parser.add_argument("--student_device", type=str, default="cuda")
    parser.add_argument("--student_dtype", type=str, default="float16")
    parser.add_argument("--student_max_source_len", type=int, default=1024)
    parser.add_argument("--student_max_target_len", type=int, default=128)
    parser.add_argument("--cons_samples", type=int, default=0)

    parser.add_argument("--target_topk", type=int, default=3)
    parser.add_argument("--split_max_steps", type=int, default=12)
    # Kept only for command compatibility; not used to truncate full solution.
    parser.add_argument("--max_total_steps", type=int, default=18)
    parser.add_argument("--allow_local_correct", action="store_true")

    args = parser.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.makedirs(os.path.dirname(args.output_jsonl), exist_ok=True)

    rows = load_jsonl(args.input_jsonl, max_samples=args.max_samples)
    done_ids = read_done_ids(args.output_jsonl)
    pending = [x for x in rows if str(x.get("sample_id", "")).strip() not in done_ids]

    print(f"Loaded rows: {len(rows)}")
    print(f"Already done: {len(done_ids)}")
    print(f"Pending: {len(pending)}")
    print(f"output_jsonl={args.output_jsonl}")
    print(f"teacher_model={args.model}")
    print(f"fallback_model={args.fallback_model}")
    print(f"student_model_path={args.student_model_path}")
    print(f"target_topk={args.target_topk}, split_max_steps={args.split_max_steps}")
    print(f"allow_local_correct={args.allow_local_correct}")

    buffer: List[Dict] = []
    changed_counter = 0
    cand_counter = Counter()
    reason_counter = Counter()
    base_steps_list = []

    def flush():
        nonlocal buffer
        if buffer:
            append_jsonl(args.output_jsonl, buffer)
            buffer = []

    with ThreadPoolExecutor(max_workers=max(1, args.num_workers)) as ex:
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
                args.cons_samples,
                args.allow_local_correct,
            )
            futures[fut] = item

        pbar = tqdm(total=len(futures), desc="Local step fix v9 candidate-gate")
        for fut in as_completed(futures):
            item = futures[fut]
            sid = str(item.get("sample_id", "")).strip()
            try:
                out = fut.result()
                dbg = out.get("fix_debug", {})
                if dbg.get("changed", False):
                    changed_counter += 1
                cand_counter[str(dbg.get("chosen_candidate_type", "keep"))] += 1
                reason_counter[str(dbg.get("reason", "unknown"))] += 1
                base_steps_list.append(int(dbg.get("base_n_steps", 0) or 0))
                buffer.append(out)
                if len(buffer) >= args.flush_every:
                    flush()
                pbar.set_postfix({
                    "changed": changed_counter,
                    "type": str(dbg.get("chosen_candidate_type", "keep")),
                    "steps": f"{dbg.get('base_n_steps','?')}->{dbg.get('final_n_steps','?')}",
                })
            except Exception as e:
                print(f"[ERROR] sample_id={sid} failed: {repr(e)}")
            pbar.update(1)
        pbar.close()

    flush()

    total = len(pending)
    print("=" * 100)
    print(f"changed={changed_counter}/{total} ({(changed_counter / total) if total else 0:.4f})")
    print("candidate_types=", dict(cand_counter))
    print("reasons=", dict(reason_counter))
    if base_steps_list:
        print(f"avg_base_steps={sum(base_steps_list) / len(base_steps_list):.2f}")
        print(f"max_base_steps={max(base_steps_list)}")
    print(f"Done. Saved to: {args.output_jsonl}")
    print("=" * 100)


if __name__ == "__main__":
    main()
