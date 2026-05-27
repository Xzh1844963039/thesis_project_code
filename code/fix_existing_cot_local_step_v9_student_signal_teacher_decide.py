#gap_repro/fix_existing_cot_local_step_v9_student_signal_teacher_decide.py
# -*- coding: utf-8 -*-
"""
V9: student-signal guided local CoT editing with teacher self-decision.

Design goals:
- Inherit v3's local edit idea, v6's student-signal target selection, and v7's candidate/gate philosophy.
- Fix the main failure mode of v8/v5: forced low-value edits.
- The teacher is allowed to KEEP. An edit is accepted only when both teacher confidence and deterministic gates agree.
- No full-solution rewrite, no truncation of the original CoT, no editing of final-answer tail.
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

ALLOWED_ACTIONS = {"keep", "step_split", "bridge_insert", "var_clarify", "local_correct"}
ACTION_BONUS = {
    "step_split": 0.35,
    "bridge_insert": 0.32,
    "var_clarify": 0.20,
    "local_correct": 0.18,
    "keep": 0.0,
}


# -----------------------------
# IO
# -----------------------------
def load_jsonl(path: str, max_samples: int = -1) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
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
    s = re.sub(r"[ \t]+\n", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text or ""))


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


def join_steps(steps: List[str]) -> str:
    return "\n".join([normalize_text(x) for x in steps if normalize_text(x)]).strip()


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
    m = re.search(r"(?:Final Answer|Answer)\s*[:：]\s*([^\n\r]+)", text, flags=re.I)
    if m:
        return m.group(1).strip()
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
    score += text.count("_")
    return score


def extract_anchor_tokens(text: str) -> List[str]:
    if not text:
        return []
    toks: List[str] = []
    toks += re.findall(r"\\[A-Za-z]+", text)
    toks += re.findall(r"-?\d+(?:\.\d+)?", text)
    toks += re.findall(r"\b[a-zA-Z]\b", text)
    if "=" in text:
        toks.append("=")
    for t in ["\\frac", "\\sqrt", "\\binom", "\\log", "\\mod"]:
        if t in text:
            toks.append(t)
    return toks


def anchor_overlap(a: str, b: str) -> float:
    aa = set(extract_anchor_tokens(a))
    bb = set(extract_anchor_tokens(b))
    if not aa:
        return 1.0
    return len(aa & bb) / max(1, len(aa))


def text_similarity(a: str, b: str) -> float:
    a2 = re.sub(r"\s+", " ", (a or "").lower()).strip()
    b2 = re.sub(r"\s+", " ", (b or "").lower()).strip()
    if not a2 or not b2:
        return 0.0
    return SequenceMatcher(None, a2, b2).ratio()


def is_final_answer_step(step: str) -> bool:
    low = (step or "").lower()
    if has_boxed(step):
        return True
    cues = [
        "final answer", "the answer is", "therefore the answer", "thus the answer",
        "hence the answer", "so the answer", "correct answer", "boxed{",
        "therefore, the correct", "thus, the correct",
    ]
    return any(c in low for c in cues)


def is_answer_region(steps: List[str], idx: int) -> bool:
    if idx < 0 or idx >= len(steps):
        return True
    if is_final_answer_step(steps[idx]):
        return True
    # Protect the last answer tail only when it looks like a conclusion.
    if idx >= len(steps) - 1:
        return True
    tail = "\n".join(steps[idx:])
    if idx >= len(steps) - 2 and re.search(r"\\boxed\s*\{|final answer|therefore the answer|thus the answer", tail, flags=re.I):
        return True
    return False


# -----------------------------
# Robust but coarse splitter
# -----------------------------
def _is_step_header(line: str) -> bool:
    s = line.strip()
    return bool(re.match(r"^(?:#{1,4}\s*)?(?:Step\s*\d+(?:\.\d+)?|\d+\s*[\).]|[A-Z]\.)\s*[:：\-]", s, flags=re.I))


def _is_final_heading(line: str) -> bool:
    return bool(re.search(r"^(?:#{1,4}\s*)?(?:final answer|answer|conclusion)\b", line.strip(), flags=re.I))


def _merge_tiny_blocks(blocks: List[str]) -> List[str]:
    out: List[str] = []
    for b in blocks:
        b = normalize_text(b)
        if not b:
            continue
        # Formula-only or very short fragments are usually part of surrounding reasoning.
        formula_only = bool(re.fullmatch(r"(?:\\\[[\s\S]*?\\\]|\$\$[\s\S]*?\$\$|\$[^$]+\$)", b.strip()))
        if out and (word_count(b) <= 7 or formula_only or re.match(r"^[-*]\s+", b)):
            out[-1] = normalize_text(out[-1] + "\n" + b)
        else:
            out.append(b)
    return out


def _split_long_block(block: str) -> List[str]:
    block = normalize_text(block)
    if word_count(block) <= 150:
        return [block]

    # Split only on strong discourse markers, not on every sentence.
    protected = block
    parts = re.split(
        r"(?=(?:\n|\s)(?:Next,|Then,|Now,|Thus,|Therefore,|Hence,|Finally,|We now|Substituting|Solving|Simplifying|Rearranging)\b)",
        protected,
    )
    parts = [normalize_text(p) for p in parts if normalize_text(p)]
    if len(parts) <= 1:
        return [block]

    merged: List[str] = []
    cur = ""
    for p in parts:
        if not cur:
            cur = p
        elif word_count(cur) < 45:
            cur = normalize_text(cur + " " + p)
        else:
            merged.append(cur)
            cur = p
    if cur:
        merged.append(cur)
    return merged


def split_steps(text: str, split_max_steps: int = 12) -> List[str]:
    """Coarse step splitter. It should find logical blocks, not bullet-level fragments."""
    text = normalize_text(text)
    if not text:
        return []

    raw_lines = text.splitlines()
    blocks: List[str] = []
    cur: List[str] = []
    in_display = False

    def flush() -> None:
        nonlocal cur
        if cur:
            blocks.append(normalize_text("\n".join(cur)))
            cur = []

    for raw in raw_lines:
        line = raw.rstrip()
        s = line.strip()
        if not s:
            # Blank line separates only if current block is already substantial.
            if cur and word_count("\n".join(cur)) >= 25 and not in_display:
                flush()
            continue

        starts_display = ("\\[" in s or "$$" in s)
        ends_display = ("\\]" in s or "$$" in s)
        if starts_display and not ends_display:
            in_display = True
        elif starts_display and ends_display:
            in_display = False

        if not in_display and (_is_step_header(s) or _is_final_heading(s)):
            flush()
            cur.append(s)
        else:
            cur.append(s)

        if in_display and ends_display:
            in_display = False

    flush()

    if len(blocks) <= 2:
        # Fallback: split by numbered/Step markers in one-line CoTs.
        parts = re.split(r"(?=(?:^|\s)(?:#{1,4}\s*)?(?:Step\s*\d+(?:\.\d+)?|\d+\s*[\).])\s*[:：\-])", text, flags=re.I)
        parts = [normalize_text(p) for p in parts if normalize_text(p)]
        if len(parts) >= 3:
            blocks = parts

    if len(blocks) <= 2:
        # Last fallback: paragraph/sentence grouping, not sentence-level splitting.
        sents = re.split(r"(?<=[.!?。])\s+(?=(?:Next|Then|Now|Thus|Therefore|Hence|Finally|We|This|The|Let)\b)", text)
        sents = [normalize_text(x) for x in sents if normalize_text(x)]
        grouped: List[str] = []
        cur_s = ""
        for s in sents:
            if not cur_s:
                cur_s = s
            elif word_count(cur_s) < 55:
                cur_s = normalize_text(cur_s + " " + s)
            else:
                grouped.append(cur_s)
                cur_s = s
        if cur_s:
            grouped.append(cur_s)
        if len(grouped) >= 3:
            blocks = grouped

    refined: List[str] = []
    for b in blocks:
        refined.extend(_split_long_block(b))
    refined = _merge_tiny_blocks(refined)

    # Do not hard truncate; only merge if absurdly many blocks.
    if len(refined) > max(18, split_max_steps + 8):
        merged: List[str] = []
        cur_b = ""
        for b in refined:
            if not cur_b:
                cur_b = b
            elif word_count(cur_b) < 80:
                cur_b = normalize_text(cur_b + "\n" + b)
            else:
                merged.append(cur_b)
                cur_b = b
        if cur_b:
            merged.append(cur_b)
        refined = merged

    return [x for x in refined if x]


# -----------------------------
# Student scorer and target selection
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


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
        if math.isnan(v) or math.isinf(v):
            return default
        return v
    except Exception:
        return default


def _minmax(vals: List[float]) -> List[float]:
    if not vals:
        return []
    vals = [_safe_float(v, 0.0) for v in vals]
    mn, mx = min(vals), max(vals)
    if abs(mx - mn) < 1e-12:
        return [0.0 for _ in vals]
    return [(v - mn) / (mx - mn) for v in vals]


def v3_like_score(step: str, idx: int, n: int) -> float:
    words = word_count(step)
    anchors = count_math_anchors(step)
    low = step.lower()
    score = 0.0
    score += min(words / 45.0, 2.2)
    if anchors >= 3:
        score += 0.9
    if "=" in step:
        score += 0.5
    if any(x in low for x in ["therefore", "thus", "hence", "so", "it follows", "substituting", "rearranging"]):
        score += 0.6
    if any(x in low for x in ["obviously", "clearly", "directly", "immediately"]):
        score += 0.9
    score += 0.35 * (idx / max(1, n - 1))
    if idx == 0:
        score -= 0.25
    if idx >= n - 2:
        score -= 0.9
    if is_final_answer_step(step):
        score -= 3.0
    return score


def choose_targets_v9(
    student: StudentScorer,
    q: str,
    steps: List[str],
    proxy_answer: str,
    topk: int,
    cons_samples: int = 0,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    n = len(steps)
    if n <= 1:
        return [], {"reason": "too_few_steps"}

    try:
        with STUDENT_LOCK:
            infos = analyze_steps_with_student(student, q, steps, proxy_answer, cons_samples=int(cons_samples))
    except Exception as e:
        infos = [{} for _ in steps]
        debug_err = str(e)
    else:
        debug_err = ""

    if not infos or len(infos) != len(steps):
        infos = [{} for _ in steps]

    risk_raw: List[float] = []
    key_raw: List[float] = []
    heur_raw: List[float] = []
    candidates: List[Dict[str, Any]] = []

    for i, s in enumerate(steps):
        info = infos[i] if i < len(infos) else {}
        step_ppl = _safe_float(info.get("step_ppl", 1.0), 1.0)
        entropy = _safe_float(info.get("step_entropy", 0.0), 0.0)
        margin = _safe_float(info.get("step_margin", 0.0), 0.0)
        jump = _safe_float(info.get("jump_score", 0.0), 0.0)
        delta = max(0.0, _safe_float(info.get("delta_ans_ppl", 0.0), 0.0))
        tok_len = max(1, int(info.get("token_len", max(1, word_count(s)))))

        risk = 0.38 * math.log(max(1.0, step_ppl)) + 0.32 * entropy + 0.30 * jump - 0.12 * margin + 0.06 * math.log(tok_len)
        key = 0.60 * delta + 0.16 * (1.0 if count_math_anchors(s) >= 3 else 0.0) + 0.12 * (1.0 if "=" in s else 0.0)
        heur = v3_like_score(s, i, n)
        risk_raw.append(risk)
        key_raw.append(key)
        heur_raw.append(heur)

    risk_n = _minmax(risk_raw)
    key_n = _minmax(key_raw)
    heur_n = _minmax(heur_raw)

    for i, s in enumerate(steps):
        if is_answer_region(steps, i):
            continue
        if word_count(s) < 10 and count_math_anchors(s) < 2:
            continue
        score = 0.95 * risk_n[i] + 0.65 * key_n[i] + 0.55 * heur_n[i]
        candidates.append({
            "idx": i,
            "score": score,
            "step_info": infos[i] if i < len(infos) else {},
            "risk_raw": risk_raw[i],
            "key_raw": key_raw[i],
            "heur_raw": heur_raw[i],
            "risk_norm": risk_n[i],
            "key_norm": key_n[i],
            "heur_norm": heur_n[i],
        })

    candidates.sort(key=lambda x: x["score"], reverse=True)
    debug = {
        "student_error": debug_err,
        "risk_raw": risk_raw,
        "key_raw": key_raw,
        "heur_raw": heur_raw,
        "risk_norm": risk_n,
        "key_norm": key_n,
        "heur_norm": heur_n,
        "step_infos": infos,
    }
    return candidates[: max(1, topk)], debug


def build_student_feedback(target: Dict[str, Any]) -> str:
    info = target.get("step_info", {}) or {}
    return (
        f"- target_score={float(target.get('score', 0.0)):.4f}\n"
        f"- step_ppl={_safe_float(info.get('step_ppl', 0.0), 0.0):.4f}\n"
        f"- step_entropy={_safe_float(info.get('step_entropy', 0.0), 0.0):.4f}\n"
        f"- step_margin={_safe_float(info.get('step_margin', 0.0), 0.0):.4f}\n"
        f"- delta_ans_ppl={_safe_float(info.get('delta_ans_ppl', 0.0), 0.0):.4f}\n"
        f"- jump_score={_safe_float(info.get('jump_score', 0.0), 0.0):.4f}\n"
    )


# -----------------------------
# Teacher prompt, parser
# -----------------------------
def build_v9_prompt(question: str, steps: List[str], target_idx: int, feedback: str) -> str:
    target_step = steps[target_idx]
    prev_text = "\n".join([f"Step {i+1}: {steps[i]}" for i in range(max(0, target_idx - 2), target_idx)]) or "(empty)"
    next_text = "\n".join([f"Step {i+1}: {steps[i]}" for i in range(target_idx + 1, min(len(steps), target_idx + 3))]) or "(empty)"
    step_block = "\n".join([f"Step {i+1}: {s}" for i, s in enumerate(steps)])

    return f"""
You are a careful math CoT editor. Your job is NOT to make the solution longer. Your job is to decide whether ONE local reasoning step contains a real learnability gap for a smaller student model.

Problem:
{question}

Full existing solution steps:
{step_block}

Target step:
Step {target_idx + 1}: {target_step}

Previous local context:
{prev_text}

Next local context:
{next_text}

Student-side signals:
{feedback}

Return JSON only, exactly in this schema:
{{
  "action": "keep" or "step_split" or "bridge_insert" or "var_clarify" or "local_correct",
  "confidence": 0.0,
  "risk_type": "none" or "hidden_jump" or "dense_algebra" or "missing_bridge" or "notation_ambiguity" or "local_error",
  "new_steps": [],
  "why_edit": "one short reason"
}}

Decision rules:
- Prefer "keep" unless there is a concrete local gap.
- Do NOT edit merely to restate, summarize, beautify, or add a transition.
- Do NOT repeat information already present in the target or next step.
- Do NOT edit the final answer or boxed answer.

Allowed edits:
1) step_split: use only when the target compresses two or more actual mathematical transformations. Return 2 short steps. Preserve the same math content; do not invent a new method.
2) bridge_insert: use only when one concrete missing bridge is needed BETWEEN the target and the next step. Return exactly 1 step to insert after the target. It must contain a concrete equation, substitution, inequality, variable relation, or logically necessary condition.
3) var_clarify: use only when a symbol/variable is genuinely undefined in the local context. Return exactly 1 clarification step to insert after the target.
4) local_correct: use only for a small local mathematical correction. Return exactly 1 replacement step. Do not rewrite a large derivation.

Bad edits to avoid:
- "This gives the standard form." / "Now solve it." / "Next calculate..." without new math.
- Splitting a normal sentence into two lines.
- Repeating the next step.
- Rewriting LaTeX incorrectly.
- Adding markdown headings or bullet formatting.
- Changing the final answer.

If unsure, return action="keep" with confidence <= 0.5 and new_steps=[].
""".strip()


def call_teacher(prompt: str, model: str, fallback_model: str, temperature: float, top_p: float, max_tokens: int, retries: int = 3) -> Tuple[str, str]:
    models = [model] + ([fallback_model] if fallback_model and fallback_model != model else [])
    last_err = None
    for k in range(retries):
        for mm in models:
            try:
                out = call_llm(prompt=prompt, model=mm, temp=temperature, top_p=top_p, max_tokens=max_tokens, clean_md=False)
                out = normalize_text(out)
                if out:
                    return out, mm
            except Exception as e:
                last_err = e
        time.sleep(1.0 * (k + 1))
    if last_err:
        raise last_err
    return "", model


def parse_teacher_json(raw: str) -> Optional[Dict[str, Any]]:
    txt = normalize_text(raw)
    if not txt:
        return None
    m = re.search(r"\{[\s\S]*\}", txt)
    if m:
        txt = m.group(0)
    try:
        obj = json.loads(txt)
    except Exception:
        return None

    action = str(obj.get("action", "keep") or "keep").strip()
    if action not in ALLOWED_ACTIONS:
        return None
    try:
        confidence = float(obj.get("confidence", 0.0) or 0.0)
    except Exception:
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))

    new_steps = obj.get("new_steps", [])
    if not isinstance(new_steps, list):
        new_steps = []
    cleaned: List[str] = []
    for s in new_steps:
        s = normalize_text(str(s))
        s = re.sub(r"^Step\s*\d+\s*[:：]\s*", "", s, flags=re.I).strip()
        if s:
            cleaned.append(s)

    if action == "keep":
        cleaned = []
    return {
        "action": action,
        "confidence": confidence,
        "risk_type": str(obj.get("risk_type", "") or "").strip(),
        "new_steps": cleaned,
        "why_edit": str(obj.get("why_edit", "") or "").strip(),
    }


# -----------------------------
# Gates
# -----------------------------
def has_empty_display_math(text: str) -> bool:
    return bool(re.search(r"\\\[\s*\\\]", text or "")) or "$$ $$" in (text or "")


def has_corrupted_latex(text: str) -> bool:
    if not text:
        return False
    bad_patterns = [
        r"\x0c", r"\x08", r"\x09", r"\x0b",
        r"(?<![A-Za-z])rac\s*\{", r"(?<![A-Za-z])imes\b", r"(?<![A-Za-z])qrt\s*\{",
        r"\\\s+[A-Za-z0-9]+\s*\\",   # e.g. \ 4 \ from malformed log base
        r"\\(?:frac|sqrt|binom|log|boxed)\b(?!\s*\{)",
    ]
    return any(re.search(p, text) for p in bad_patterns)


def has_bad_latex_balance(text: str) -> bool:
    if not text:
        return False
    if text.count("\\[") != text.count("\\]"):
        return True
    if text.count("$$") % 2 != 0:
        return True
    if text.count("\\left") != text.count("\\right"):
        return True
    # Very rough brace check, not strict LaTeX parsing.
    if abs(text.count("{") - text.count("}")) >= 3:
        return True
    return False


def has_markdown_damage(text: str) -> bool:
    if not text:
        return False
    if re.search(r"\*[^*]{0,20}\*\*|\*\*[^*]{0,20}\*($|\s)", text):
        return True
    if re.search(r"^#{1,6}\s", text.strip()):
        return True
    return False


def is_vague_or_low_value(text: str) -> bool:
    low = re.sub(r"\s+", " ", (text or "").lower()).strip()
    vague = [
        "this gives the standard form", "this leads to", "now solve it", "now calculate",
        "we can proceed", "we will use this", "next calculate", "next, calculate",
        "this is useful", "this makes it easier", "we can summarize", "we will follow these steps",
        "we have the segments defined", "the equation in standard form", "now divide",
        "next, we will evaluate", "we will need to find", "we can set up the equation",
    ]
    if any(v in low for v in vague):
        return True
    # Pure transition sentence without math anchor.
    if not re.search(r"-?\d|=|\\[A-Za-z]+|\b[a-zA-Z]\s*=", text or ""):
        if re.search(r"^(thus|therefore|hence|so|next|now|then|finally)\b", low):
            return True
    return False


def candidate_duplicates_context(candidate_text: str, context_steps: List[str], threshold: float = 0.72) -> bool:
    cand = normalize_text(candidate_text)
    if not cand:
        return True
    for s in context_steps:
        sim = text_similarity(cand, s)
        if sim >= threshold:
            return True
        if cand.lower() in re.sub(r"\s+", " ", s.lower()) and word_count(cand) >= 6:
            return True
    return False


def is_safe_insert_position(steps: List[str], target_idx: int) -> Tuple[bool, str]:
    if target_idx < 0 or target_idx >= len(steps):
        return False, "bad_target"
    if is_answer_region(steps, target_idx):
        return False, "answer_region"
    target = steps[target_idx]
    nxt = steps[target_idx + 1] if target_idx + 1 < len(steps) else ""
    if has_bad_latex_balance(target):
        return False, "target_latex_unbalanced"
    if target.strip().endswith(":") and re.match(r"^(\\\[|\$\$|\\\(|\$)", nxt.strip()):
        return False, "colon_before_formula"
    if re.search(r"final answer|\\boxed", nxt, flags=re.I):
        return False, "before_final_answer"
    return True, "ok"


def apply_candidate(steps: List[str], target_idx: int, cand: Dict[str, Any]) -> List[str]:
    action = cand["action"]
    new_steps = [normalize_text(x) for x in cand.get("new_steps", []) if normalize_text(x)]
    if action == "keep" or not new_steps:
        return steps[:]
    if action == "step_split":
        return steps[:target_idx] + new_steps + steps[target_idx + 1:]
    if action in {"bridge_insert", "var_clarify"}:
        return steps[:target_idx + 1] + new_steps[:1] + steps[target_idx + 1:]
    if action == "local_correct":
        return steps[:target_idx] + new_steps[:1] + steps[target_idx + 1:]
    return steps[:]


def local_gate(base_steps: List[str], target_idx: int, cand: Dict[str, Any], allow_var_clarify: bool, allow_local_correct: bool) -> Tuple[bool, str, Dict[str, Any]]:
    action = cand.get("action", "keep")
    conf = float(cand.get("confidence", 0.0) or 0.0)
    new_steps = [normalize_text(x) for x in cand.get("new_steps", []) if normalize_text(x)]
    target = base_steps[target_idx]
    prev_step = base_steps[target_idx - 1] if target_idx > 0 else ""
    next_step = base_steps[target_idx + 1] if target_idx + 1 < len(base_steps) else ""
    new_text = join_steps(new_steps)

    meta: Dict[str, Any] = {
        "confidence": conf,
        "target_words": word_count(target),
        "local_words": word_count(new_text),
        "overlap_target": anchor_overlap(target, new_text),
        "sim_target": text_similarity(target, new_text),
        "sim_next": text_similarity(new_text, next_step),
        "sim_prev": text_similarity(new_text, prev_step),
    }

    if action == "keep":
        return False, "teacher_keep", meta
    if action not in ALLOWED_ACTIONS:
        return False, "bad_action", meta
    if action == "var_clarify" and not allow_var_clarify:
        return False, "var_clarify_disabled", meta
    if action == "local_correct" and not allow_local_correct:
        return False, "local_correct_disabled", meta
    if conf < 0.72:
        return False, "low_confidence", meta
    if not new_steps:
        return False, "empty_new_steps", meta
    if is_answer_region(base_steps, target_idx):
        return False, "target_in_answer_region", meta

    if has_empty_display_math(new_text) or has_corrupted_latex(new_text) or has_bad_latex_balance(new_text) or has_markdown_damage(new_text):
        return False, "bad_format_or_latex", meta
    if is_vague_or_low_value(new_text):
        return False, "low_value_text", meta

    local_context = [x for x in [prev_step, target, next_step] if x]
    if action in {"bridge_insert", "var_clarify"}:
        ok_pos, pos_reason = is_safe_insert_position(base_steps, target_idx)
        if not ok_pos:
            return False, f"unsafe_insert_{pos_reason}", meta
        if len(new_steps) != 1:
            return False, "insert_must_be_one_step", meta
        if word_count(new_text) < 8 or word_count(new_text) > 32:
            return False, "insert_bad_length", meta
        if candidate_duplicates_context(new_text, local_context, threshold=0.68):
            return False, "duplicate_context", meta
        # Bridge must connect target and next, not be a random aside.
        if action == "bridge_insert":
            if not re.search(r"-?\d|=|\\[A-Za-z]+|\b[a-zA-Z]\s*=", new_text):
                return False, "bridge_no_concrete_math", meta
            ov = max(anchor_overlap(target, new_text), anchor_overlap(next_step, new_text) if next_step else 0.0)
            meta["bridge_context_overlap"] = ov
            if ov < 0.18:
                return False, "bridge_not_connected", meta
        if action == "var_clarify":
            if not re.search(r"\b(let|denote|where|represents|means|is defined as)\b", new_text.lower()):
                return False, "var_clarify_not_definition", meta

    elif action == "step_split":
        if len(new_steps) not in {2, 3}:
            return False, "split_needs_2_or_3_steps", meta
        tw = word_count(target)
        if tw < 28 and count_math_anchors(target) < 4:
            return False, "target_not_dense_enough_for_split", meta
        if any(word_count(s) < 5 for s in new_steps):
            return False, "split_fragment_too_short", meta
        ratio = word_count(new_text) / max(1, word_count(target))
        meta["length_ratio_local"] = ratio
        if ratio < 0.72 or ratio > 1.45:
            return False, "split_length_ratio_bad", meta
        if anchor_overlap(target, new_text) < 0.60:
            return False, "split_lost_anchors", meta
        # Reject purely stylistic split of an already simple sentence.
        if count_math_anchors(target) < 3 and text_similarity(target, " ".join(new_steps)) > 0.92:
            return False, "stylistic_split", meta

    elif action == "local_correct":
        if len(new_steps) != 1:
            return False, "correct_must_be_one_step", meta
        ratio = word_count(new_text) / max(1, word_count(target))
        meta["length_ratio_local"] = ratio
        if ratio < 0.70 or ratio > 1.25:
            return False, "correct_length_ratio_bad", meta
        if anchor_overlap(target, new_text) < 0.65:
            return False, "correct_lost_anchors", meta
        if conf < 0.84:
            return False, "correct_needs_high_confidence", meta

    return True, "ok", meta


def global_quality_gate(base_steps: List[str], edited_steps: List[str]) -> Tuple[bool, str]:
    base_text = join_steps(base_steps)
    new_text = join_steps(edited_steps)
    if not new_text:
        return False, "blank"
    if has_boxed(base_text):
        if not has_boxed(new_text):
            return False, "lost_boxed"
        # Do not alter final answer content.
        if extract_last_boxed(base_text) and extract_last_boxed(new_text) and extract_last_boxed(base_text) != extract_last_boxed(new_text):
            return False, "changed_boxed_answer"
    base_words = word_count(base_text)
    new_words = word_count(new_text)
    ratio = new_words / max(1, base_words)
    if ratio < 0.88 or ratio > 1.16:
        return False, "bad_global_word_ratio"
    if len(edited_steps) > len(base_steps) + 2:
        return False, "too_many_added_steps"
    if count_math_anchors(base_text) >= 6 and count_math_anchors(new_text) < int(count_math_anchors(base_text) * 0.75):
        return False, "lost_math_anchors_global"
    if has_empty_display_math(new_text) or has_corrupted_latex(new_text) or has_bad_latex_balance(new_text):
        return False, "bad_global_latex"
    return True, "ok"


def candidate_score(target_score: float, cand: Dict[str, Any], meta: Dict[str, Any]) -> float:
    action = cand.get("action", "keep")
    conf = float(cand.get("confidence", 0.0) or 0.0)
    overlap = float(meta.get("overlap_target", 0.0) or 0.0)
    # Prefer concrete edits but do not over-reward length.
    return 0.42 * conf + 0.22 * min(1.0, target_score / 2.0) + 0.20 * overlap + ACTION_BONUS.get(action, 0.0)


# -----------------------------
# Main processing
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
    allow_var_clarify: bool,
    allow_local_correct: bool,
) -> Dict[str, Any]:
    q = str(item.get("question", "")).strip()
    existing_cot = extract_existing_cot(item)
    if not q or not existing_cot:
        raise ValueError("missing question or existing cot")

    base_steps = split_steps(existing_cot, split_max_steps=split_max_steps)
    if len(base_steps) < 3:
        fixed_cot = join_steps(base_steps) if base_steps else existing_cot
        return build_train_record(item, fixed_cot, {
            "version": "v9_student_signal_teacher_decide",
            "changed": False,
            "fallback": True,
            "reason": "too_few_steps_after_split",
            "base_n_steps": len(base_steps),
            "final_n_steps": len(base_steps),
            "base_words": word_count(existing_cot),
            "final_words": word_count(fixed_cot),
        })

    proxy_answer = extract_proxy_final_answer(existing_cot)
    student = get_student(student_model_path, student_device, student_dtype, student_max_source_len, student_max_target_len)
    targets, target_select_debug = choose_targets_v9(student, q, base_steps, proxy_answer, target_topk, cons_samples=cons_samples)

    eval_infos: List[Dict[str, Any]] = []
    valid: List[Tuple[float, Dict[str, Any], List[str], Dict[str, Any], int, str]] = []

    for target in targets:
        target_idx = int(target["idx"])
        if is_answer_region(base_steps, target_idx):
            continue
        prompt = build_v9_prompt(q, base_steps, target_idx, build_student_feedback(target))
        raw, actual_model = call_teacher(prompt, model, fallback_model, temperature, top_p, max_tokens)
        parsed = parse_teacher_json(raw)
        info_base = {
            "target_idx": target_idx,
            "target_1based": target_idx + 1,
            "target_score": float(target.get("score", 0.0)),
            "target_preview": base_steps[target_idx][:240],
            "actual_model": actual_model,
            "raw_preview": raw[:350],
        }
        if parsed is None:
            eval_infos.append({**info_base, "gate_reason": "bad_json"})
            continue
        eval_infos.append({**info_base, "teacher_action": parsed.get("action"), "teacher_confidence": parsed.get("confidence"), "teacher_why": parsed.get("why_edit")})

        ok, reason, meta = local_gate(base_steps, target_idx, parsed, allow_var_clarify=allow_var_clarify, allow_local_correct=allow_local_correct)
        if not ok:
            eval_infos.append({**info_base, "cand": parsed, "gate_reason": reason, "meta": meta})
            continue

        edited_steps = apply_candidate(base_steps, target_idx, parsed)
        if join_steps(edited_steps) == join_steps(base_steps):
            eval_infos.append({**info_base, "cand": parsed, "gate_reason": "unchanged_after_apply", "meta": meta})
            continue

        gok, greason = global_quality_gate(base_steps, edited_steps)
        if not gok:
            eval_infos.append({**info_base, "cand": parsed, "gate_reason": greason, "meta": meta})
            continue

        score = candidate_score(float(target.get("score", 0.0)), parsed, meta)
        eval_infos.append({**info_base, "cand": parsed, "accepted": True, "score": score, "meta": meta})
        valid.append((score, parsed, edited_steps, meta, target_idx, actual_model))

    if valid:
        valid.sort(key=lambda x: x[0], reverse=True)
        best_score, best_cand, final_steps, best_meta, chosen_target_idx, actual_model = valid[0]
        fixed_cot = join_steps(final_steps)
        changed = True
        chosen_type = best_cand.get("action", "keep")
        reason = "best_valid_v9_candidate"
        chosen_steps = best_cand.get("new_steps", [])
    else:
        final_steps = base_steps
        fixed_cot = join_steps(final_steps)
        changed = False
        chosen_type = "keep"
        reason = "no_valid_candidate_keep_original"
        chosen_steps = []
        best_meta = {}
        best_score = 0.0
        chosen_target_idx = int(targets[0]["idx"]) if targets else -1
        actual_model = model

    debug_info = {
        "version": "v9_student_signal_teacher_decide",
        "requested_fix_model": model,
        "actual_fix_model": actual_model,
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
        "base_words": word_count(join_steps(base_steps)),
        "final_words": word_count(fixed_cot),
        "target_select_debug": target_select_debug,
        "candidate_eval_infos": eval_infos,
    }
    return build_train_record(item, fixed_cot, debug_info)


# -----------------------------
# CLI
# -----------------------------
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_jsonl", type=str, default="/data/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_final.jsonl")
    parser.add_argument("--output_jsonl", type=str, default="/data/xzh/gap_repro/data/srft_openr1_math_46k_fixed100_gpt4omini_cot_v9_student_signal_teacher_decide.jsonl")
    parser.add_argument("--max_samples", type=int, default=100)
    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--fallback_model", type=str, default="")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_tokens", type=int, default=520)
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--flush_every", type=int, default=10)

    parser.add_argument("--student_model_path", type=str, required=True)
    parser.add_argument("--student_device", type=str, default="cuda")
    parser.add_argument("--student_dtype", type=str, default="float16")
    parser.add_argument("--student_max_source_len", type=int, default=1024)
    parser.add_argument("--student_max_target_len", type=int, default=128)
    parser.add_argument("--cons_samples", type=int, default=0)

    parser.add_argument("--target_topk", type=int, default=2)
    parser.add_argument("--split_max_steps", type=int, default=12)
    # Kept only for backward command compatibility; v9 does not truncate by this.
    parser.add_argument("--max_total_steps", type=int, default=18)
    parser.add_argument("--allow_var_clarify", action="store_true")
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
    print(f"allow_var_clarify={args.allow_var_clarify}, allow_local_correct={args.allow_local_correct}")

    buffer: List[Dict[str, Any]] = []
    changed_counter = 0
    cand_counter: Counter = Counter()
    reason_counter: Counter = Counter()
    base_steps_list: List[int] = []

    def flush() -> None:
        nonlocal buffer
        if buffer:
            append_jsonl(args.output_jsonl, buffer)
            buffer = []

    with ThreadPoolExecutor(max_workers=max(1, args.num_workers)) as ex:
        futures = {
            ex.submit(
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
                args.allow_var_clarify,
                args.allow_local_correct,
            ): item for item in pending
        }
        pbar = tqdm(total=len(pending), desc="Local step fix v9 teacher-decide")
        for fut in as_completed(futures):
            item = futures[fut]
            sid = str(item.get("sample_id", "")).strip()
            try:
                out = fut.result()
                dbg = out.get("fix_debug", {})
                if dbg.get("changed", False):
                    changed_counter += 1
                cand_counter[str(dbg.get("chosen_candidate_type", "keep"))] += 1
                reason_counter[str(dbg.get("reason", ""))] += 1
                base_steps_list.append(int(dbg.get("base_n_steps", 0)))
                buffer.append(out)
                if len(buffer) >= args.flush_every:
                    flush()
                pbar.set_postfix({
                    "changed": changed_counter,
                    "type": str(dbg.get("chosen_candidate_type", "keep")),
                    "steps": f"{dbg.get('base_n_steps', '?')}->{dbg.get('final_n_steps', '?')}",
                })
            except Exception as e:
                print(f"[ERROR] sample_id={sid} failed: {e}")
            pbar.update(1)
        pbar.close()

    flush()
    total = len(pending)
    print("=" * 100)
    print(f"changed={changed_counter}/{total} ({changed_counter / total if total else 0:.4f})")
    print("candidate_types=", dict(cand_counter))
    print("reasons=", dict(reason_counter))
    if base_steps_list:
        print(f"avg_base_steps={sum(base_steps_list)/len(base_steps_list):.2f}")
        print(f"max_base_steps={max(base_steps_list)}")
    print(f"Done. Saved to: {args.output_jsonl}")
    print("=" * 100)


if __name__ == "__main__":
    main()
