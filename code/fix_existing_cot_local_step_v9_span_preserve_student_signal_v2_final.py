#gap_repro/fix_existing_cot_local_step_v9_span_preserve_student_signal_v2_final.py
# -*- coding: utf-8 -*-
"""
gap_repro/fix_existing_cot_local_step_v9_span_preserve_student_signal_v2.py

V9 span-preserve version.

Key difference from earlier v9/v8 drafts:
- We DO NOT reconstruct the whole CoT from split steps.
- We split the original CoT into editable spans with character offsets.
- If a candidate is accepted, we only replace the target span or insert after it.
- All untouched text before/after the edited local span is preserved exactly.

This script is designed to work with existing:
  src/student_scorer.py
  src/step_metrics.py
No change to those files is required for this version.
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
from dataclasses import dataclass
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
# Text extraction / basic utils
# -----------------------------
def normalize_text(s: str) -> str:
    s = (s or "").replace("\r", "\n").strip()
    s = re.sub(r"[ \t]+\n", "\n", s)
    s = re.sub(r"\n{4,}", "\n\n\n", s)
    return s.strip()


def extract_existing_cot(item: Dict) -> str:
    ans = str(item.get("answer", "") or "").strip()
    if ans:
        return ans.replace("\r", "\n").strip()

    txt = str(item.get("text", "") or "")
    marker = "<|im_start|>assistant"
    if marker in txt:
        pos = txt.find(marker)
        tail = txt[pos + len(marker):].strip()
        if tail.startswith("Answer:"):
            tail = tail[len("Answer:"):].strip()
        return tail.replace("\r", "\n").strip()
    return ""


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


def plain_for_sim(text: str) -> str:
    t = (text or "").lower()
    t = re.sub(r"[`*_#>\-]+", " ", t)
    t = re.sub(r"\\[a-zA-Z]+", " ", t)
    t = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


# -----------------------------
# Span splitter: preserve offsets
# -----------------------------
@dataclass
class Span:
    text: str
    start: int
    end: int


def _line_offsets(text: str) -> List[Tuple[int, int, str]]:
    """Return (start,end,line_without_trailing_newline), preserving original offsets."""
    out = []
    pos = 0
    for part in re.finditer(r".*?(?:\n|$)", text, flags=re.S):
        s, e = part.start(), part.end()
        if s == e:
            continue
        raw = text[s:e]
        if raw.endswith("\n"):
            line = raw[:-1]
            end_no_nl = e - 1
        else:
            line = raw
            end_no_nl = e
        out.append((s, e, line))
        pos = e
        if e >= len(text):
            break
    return out


def split_spans(text: str, split_max_steps: int = 12) -> List[Span]:
    """
    Conservative span splitter.
    It returns editable spans with original character offsets.
    Unlike old split_steps+join_steps, this lets us splice only one local span
    and keep all untouched text exactly as-is.
    """
    text = (text or "").replace("\r", "\n").strip()
    if not text:
        return []

    lines = _line_offsets(text)
    if not lines:
        return [Span(text=text, start=0, end=len(text))]

    boundaries = [0]
    in_display = False

    for idx, (s, e, line) in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue

        # start a new span at strong headings / numbered major steps, not bullets.
        is_step_heading = bool(re.match(r"^\s*(?:#{1,4}\s*)?(?:Step\s*)?\d+(?:\.\d+)?[.)：:]\s+", line, flags=re.I))
        is_md_step_heading = bool(re.match(r"^\s*#{1,4}\s*(?:Step\s*)?\d+", line, flags=re.I))
        is_final_heading = bool(re.search(r"final answer|答案", stripped, flags=re.I))

        # Keep display math attached to surrounding span.
        if "\\[" in stripped or "$$" in stripped or "\\begin" in stripped:
            in_display = True
        if "\\]" in stripped or "$$" in stripped or "\\end" in stripped:
            in_display = False

        if idx > 0 and not in_display and (is_step_heading or is_md_step_heading or is_final_heading):
            if s not in boundaries:
                boundaries.append(s)

    # If heading-based split is too coarse, split on double newlines.
    if len(boundaries) < 4:
        boundaries = [0]
        for m in re.finditer(r"\n\s*\n(?=\S)", text):
            pos = m.end()
            if pos not in boundaries:
                boundaries.append(pos)

    # If still too coarse, split on strong sentence transitions into paragraph-like spans.
    if len(boundaries) < 4 and word_count(text) > 220:
        boundaries = [0]
        for m in re.finditer(r"(?<=[.!?。])\s+(?=(?:Next|Now|Thus|Therefore|Hence|Since|Then|Finally|We|The|This)\b)", text):
            if m.end() not in boundaries:
                boundaries.append(m.end())

    boundaries = sorted(set([b for b in boundaries if 0 <= b < len(text)] + [len(text)]))
    spans = []
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        raw = text[a:b]
        if raw.strip():
            # Trim leading/trailing whitespace inside span while adjusting offsets.
            lead = len(raw) - len(raw.lstrip())
            trail = len(raw.rstrip())
            start = a + lead
            end = a + trail
            if start < end:
                spans.append(Span(text=text[start:end], start=start, end=end))

    # Merge if too many spans. We keep exact substrings from original text.
    if len(spans) > max(4, split_max_steps):
        merged: List[Span] = []
        buf_start = spans[0].start
        buf_end = spans[0].end
        buf_words = word_count(spans[0].text)
        for sp in spans[1:]:
            should_flush = buf_words >= 70 or has_boxed(text[buf_start:buf_end]) or re.search(r"final answer", text[buf_start:buf_end], flags=re.I)
            if should_flush:
                merged.append(Span(text=text[buf_start:buf_end], start=buf_start, end=buf_end))
                buf_start, buf_end, buf_words = sp.start, sp.end, word_count(sp.text)
            else:
                buf_end = sp.end
                buf_words += word_count(sp.text)
        merged.append(Span(text=text[buf_start:buf_end], start=buf_start, end=buf_end))
        spans = merged

    return spans if spans else [Span(text=text, start=0, end=len(text))]


def spans_to_steps(spans: List[Span]) -> List[str]:
    return [sp.text.strip() for sp in spans if sp.text.strip()]


def is_finalish_step(step: str) -> bool:
    low = (step or "").lower()
    if has_boxed(step):
        return True
    return any(x in low for x in [
        "final answer", "the answer is", "therefore the answer",
        "thus the answer", "hence the answer", "so the answer", "\\boxed"
    ])


def has_markdown_heading_or_list(step: str) -> bool:
    t = step or ""
    return bool(
        re.search(r"^\s*#{1,4}\s+", t, flags=re.M)
        or re.search(r"^\s*\d+[.)]\s*\*\*", t, flags=re.M)
        or re.search(r"^\s*\*\*[^*]{2,80}\*\*\s*:", t, flags=re.M)
        or re.search(r"^\s*[-*]\s+", t, flags=re.M)
    )


def is_setup_or_inventory_span(step: str) -> bool:
    low = re.sub(r"\s+", " ", (step or "").lower()).strip()
    setup_cues = [
        "to solve", "we start", "we begin", "we will follow",
        "given the", "we are given", "the problem states",
        "define variables", "identify the", "understanding",
        "configuration", "the general equation", "in our case",
        "the center is", "the radius is", "the following data",
        "the integers from", "list the prices",
    ]
    derivation_cues = [
        "implies", "therefore", "thus", "hence", "substituting",
        "rearranging", "combining", "simplifying", "expanding",
        "equating", "we get", "solving", "=", "\\implies",
    ]
    if any(c in low for c in setup_cues) and not any(c in low for c in derivation_cues):
        return True
    if word_count(step) > 120 and any(c in low for c in ["given", "we are given", "define", "identify"]):
        return True
    return False


def candidate_repeats_anywhere(original: str, cand_text: str) -> bool:
    a = plain_for_sim(cand_text)
    b = plain_for_sim(original)
    if len(a) >= 28 and a in b:
        return True
    sents = re.split(r"(?<=[.!?。])\s+|\n+", original or "")
    for sent in sents:
        sent = sent.strip()
        if len(sent) < 25:
            continue
        if text_sim(cand_text, sent) >= 0.78:
            return True
    return False


def refers_to_future_equation(cand_text: str, prev_and_target: str) -> bool:
    low = (cand_text or "").lower()
    ctx = (prev_and_target or "").lower()
    m = re.search(r"equation\s*(\d+)", low)
    if m and f"equation {m.group(1)}" not in ctx:
        return True
    if re.search(r"from equation\s*\d+|using equation\s*\d+|substituting .* into equation\s*\d+", low):
        return True
    return False


# -----------------------------
# Bad candidate detectors
# -----------------------------
def is_bad_latex_or_format(text: str) -> bool:
    if not text:
        return True
    t = text
    if re.search(r"\\\[\s*\\\]", t) or re.search(r"\$\$\s*\$\$", t):
        return True
    bad_patterns = [
        r"(?<![A-Za-z])imes\b",
        r"(?<![A-Za-z])rac\s*\{",
        r"\\x0c", r"\x0c",
        r"\\\s+\d+\s+\\",
        r"\\left(?![({\[])",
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
        "identify the representation options",
        "list the prices",
        "identify the total prices",
        "we have found two valid pairs",
        "recognize that",
        "now, we substitute",
        "taking logarithm base",
        "this means that",
        "we have shown that",
        "this leads us to the equation",
        "the total area of the smaller triangles",
        "the maximum contribution from a term",
        "this means we need to find",
    ]
    if any(g in low for g in generic):
        return True
    # reject pure planning sentence without math content
    if word_count(text) <= 14 and re.search(r"^(next|now|then|thus|therefore|we will|we can)\b", low):
        if not re.search(r"-?\d|=|\\[A-Za-z]|\b[a-zA-Z]\s*=", text):
            return True
    return False


def candidate_duplicates_context(cand_text: str, context_steps: List[str], threshold: float = 0.76) -> bool:
    ct = normalize_text(cand_text)
    if not ct:
        return True
    a_plain = plain_for_sim(ct)
    for s in context_steps:
        if not s:
            continue
        if text_sim(ct, s) >= threshold:
            return True
        b_plain = plain_for_sim(s)
        if len(a_plain) > 25 and len(b_plain) > 25:
            if a_plain in b_plain or b_plain in a_plain:
                if min(len(a_plain), len(b_plain)) / max(len(a_plain), len(b_plain)) > 0.35:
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
    if re.search(r"therefore|thus|hence|so|it follows|which gives|this gives|substituting|rearranging|combining", low):
        score += 0.65
    if re.search(r"obviously|clearly|directly|immediately", low):
        score += 0.8
    score += 0.45 * (idx / max(1, n - 1))
    if idx >= n - 1:
        score -= 4.0
    if idx >= n - 2:
        score -= 1.2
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
    except Exception as e:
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
            key += 0.20
        if "=" in s:
            key += 0.15
        heur_raw.append(v3_heuristic_score(s, i, n))
        risk_raw.append(risk)
        key_raw.append(key)

    heur = minmax(heur_raw)
    risk = minmax(risk_raw)
    key = minmax(key_raw)

    targets, all_debug = [], []
    for i, s in enumerate(steps):
        info = infos[i] if i < len(infos) else {}
        score = 0.58 * risk[i] + 0.48 * heur[i] + 0.42 * key[i]
        blocked_reason = ""
        if is_finalish_step(s):
            blocked_reason = "finalish"
        elif i >= n - 1:
            blocked_reason = "last_step"
        elif i == 0:
            blocked_reason = "opening_setup_span"
        elif word_count(s) < 8:
            blocked_reason = "too_short"
        elif is_setup_or_inventory_span(s):
            blocked_reason = "setup_or_inventory_span"
        elif count_math_anchors(s) == 0 and word_count(s) < 32:
            blocked_reason = "non_math_short_step"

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
        'Only propose a candidate that adds a real executable bridge or splits a dense derivation.'
    )


def build_prompt(question: str, steps: List[str], target_idx: int, feedback: str) -> str:
    # Full solution is for context only. We will splice the chosen edit into the original string.
    step_block = "\n\n".join([f"[Chunk {i+1}]\n{s}" for i, s in enumerate(steps)])
    target_step = steps[target_idx]
    prev_text = "\n\n".join([f"[Chunk {i+1}]\n{steps[i]}" for i in range(max(0, target_idx - 2), target_idx)])
    next_text = "\n\n".join([f"[Chunk {i+1}]\n{steps[i]}" for i in range(target_idx + 1, min(len(steps), target_idx + 3))])
    if not prev_text.strip():
        prev_text = "(empty)"
    if not next_text.strip():
        next_text = "(empty)"

    return f"""
You are improving ONE local chunk of an existing math chain-of-thought for student-model SFT.

Important:
- The original solution format will be preserved by code.
- You only propose the replacement/bridge text for the target chunk.
- Do not rewrite unrelated chunks.

Problem:
{question}

Full existing solution chunks:
{step_block}

Target chunk:
[Chunk {target_idx + 1}]
{target_step}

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
      "new_steps": ["first executable step", "second executable step"],
      "why": "what hidden jump this fixes"
    }},
    {{
      "type": "bridge_insert",
      "new_steps": ["one bridge sentence/equation to insert AFTER the target chunk"],
      "why": "what missing bridge this adds"
    }},
    {{
      "type": "local_correct",
      "new_steps": ["one corrected local replacement"],
      "why": "what local error this fixes"
    }}
  ]
}}

Rules:
- Produce 2 to 3 real candidates if possible.
- Do NOT produce generic planning sentences such as "we will solve this equation" or "this gives the standard form".
- Do NOT summarize or repeat the next chunk.
- Do NOT edit the final answer.
- For step_split, split a dense derivation into two executable math steps. Do not merely cut a sentence in half.
- For bridge_insert, add a missing intermediate relation that directly connects the target chunk to the next chunk.
- Keep equations, variables, numbers, and symbols unchanged unless locally correcting an error.
- No markdown fences.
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


def clean_candidate_step(s: str, max_words: int = 70) -> str:
    s = normalize_text(str(s))
    s = re.sub(r"^Step\s*\d+\s*[:.]\s*", "", s, flags=re.I).strip()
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
# Span-level apply / gate
# -----------------------------
def apply_candidate_to_text(original: str, spans: List[Span], target_idx: int, cand: Dict[str, Any]) -> Tuple[str, str]:
    typ = cand.get("type", "")
    new_units = [normalize_text(x) for x in cand.get("new_steps", []) if normalize_text(x)]
    if not new_units or target_idx < 0 or target_idx >= len(spans):
        return original, ""
    sp = spans[target_idx]
    if typ == "bridge_insert":
        insert = "\n" + new_units[0].strip() + "\n"
        return original[:sp.end] + insert + original[sp.end:], insert
    if typ == "step_split":
        repl = "\n".join([x.strip() for x in new_units[:2]])
        return original[:sp.start] + repl + original[sp.end:], repl
    if typ == "local_correct":
        repl = new_units[0].strip()
        return original[:sp.start] + repl + original[sp.end:], repl
    return original, ""


def local_context(steps: List[str], idx: int, radius: int = 1) -> List[str]:
    return steps[max(0, idx - radius): min(len(steps), idx + radius + 1)]


def gate_candidate(original: str, spans: List[Span], steps: List[str], target_idx: int, cand: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
    typ = cand.get("type", "")
    cand_steps = cand.get("new_steps", []) or []
    cand_text = "\n".join(cand_steps)
    target = steps[target_idx]
    prev_step = steps[target_idx - 1] if target_idx > 0 else ""
    next_step = steps[target_idx + 1] if target_idx + 1 < len(steps) else ""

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
    if is_setup_or_inventory_span(target):
        return False, "bad_target_setup_or_inventory", meta
    if candidate_repeats_anywhere(original, cand_text):
        return False, "candidate_already_in_original", meta
    prev_and_target = "\n".join([prev_step, target])
    if refers_to_future_equation(cand_text, prev_and_target):
        return False, "candidate_refers_to_future_equation", meta
    if has_boxed(cand_text):
        return False, "candidate_mentions_boxed", meta
    if candidate_duplicates_context(cand_text, local_context(steps, target_idx, radius=2), threshold=0.76):
        return False, "duplicates_context", meta

    edited_text, changed_region = apply_candidate_to_text(original, spans, target_idx, cand)
    if edited_text == original:
        return False, "unchanged", meta
    if has_boxed(original) and not has_boxed(edited_text):
        return False, "lost_boxed", meta
    base_words = word_count(original)
    edited_words = word_count(edited_text)
    if edited_words > max(int(base_words * 1.14), base_words + 42):
        return False, "too_long_global", meta
    if edited_words < int(base_words * 0.88):
        return False, "too_short_global", meta

    if typ == "step_split":
        if len(cand_steps) != 2:
            return False, "bad_step_split_count", meta
        w1, w2 = word_count(cand_steps[0]), word_count(cand_steps[1])
        if w1 < 8 or w2 < 8:
            return False, "split_part_too_short", meta
        if has_markdown_heading_or_list(target):
            return False, "split_would_destroy_structure", meta
        if count_math_anchors(target) < 2:
            return False, "split_target_not_math_dense", meta
        if word_count(target) < 36:
            return False, "split_target_too_short", meta
        # If the split is just a generic restatement without preserving math anchors, reject.
        if count_math_anchors(cand_text) < max(1, int(0.55 * count_math_anchors(target))):
            return False, "split_lost_math_anchor", meta
        if meta["sim_target"] < 0.35 and meta["overlap"] < 0.35:
            return False, "split_not_grounded", meta
        if any(re.search(r"^(to|we|this|it)\b", x.lower()) and count_math_anchors(x) == 0 and word_count(x) < 16 for x in cand_steps):
            return False, "mechanical_split", meta

    elif typ == "bridge_insert":
        if not safe_insert_position(steps, target_idx):
            return False, "unsafe_insert_position", meta
        if target_idx <= 0:
            return False, "bridge_after_opening_blocked", meta
        if count_math_anchors(target) < 2 or word_count(target) < 18:
            return False, "bridge_target_not_derivational", meta
        if word_count(cand_text) < 10 or word_count(cand_text) > 38:
            return False, "bad_bridge_length", meta
        if not meta["has_anchor"]:
            return False, "bridge_no_math_anchor", meta
        if not re.search(r"=|\\frac|\\sqrt|\\binom|\\log|\\mod|\\equiv|\\cdot|\\times|\^|\bbecause\b|\bsince\b|\btherefore\b|\bso\b", cand_text, flags=re.I):
            return False, "bridge_not_executable", meta
        target_overlap = local_anchor_overlap(target, cand_text)
        next_overlap = local_anchor_overlap(next_step, cand_text) if next_step else 0.0
        meta["target_overlap"] = target_overlap
        meta["next_overlap"] = next_overlap
        if max(target_overlap, next_overlap) < 0.22:
            return False, "bridge_not_connected", meta
        if meta["sim_next"] > 0.58 or meta["sim_target"] > 0.72:
            return False, "bridge_repeats_context", meta
        if re.match(r"^(next|now|then),?\s+we\s+(will|can|need to)\b", cand_text.lower()) and word_count(cand_text) < 18:
            return False, "generic_bridge", meta

    elif typ == "local_correct":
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
    score += 0.34 if typ == "step_split" else 0.27 if typ == "bridge_insert" else 0.18
    score += 0.25 * min(1.0, float(meta.get("overlap", 0.0)))
    if meta.get("has_anchor"):
        score += 0.12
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

    spans = split_spans(existing_cot, split_max_steps=split_max_steps)
    steps = spans_to_steps(spans)
    if len(steps) < 3:
        fixed_cot = existing_cot
        return build_train_record(item, fixed_cot, {
            "version": "v9_span_preserve_student_signal_v2",
            "changed": False,
            "fallback": True,
            "reason": "too_few_spans_after_split",
            "base_n_steps": len(steps),
            "final_n_steps": len(steps),
            "base_words": word_count(existing_cot),
            "final_words": word_count(existing_cot),
        })

    proxy_answer = extract_proxy_final_answer(existing_cot)
    student = get_student(student_model_path, student_device, student_dtype, student_max_source_len, student_max_target_len)
    targets, target_all_debug = choose_targets(student, q, steps, proxy_answer, topk=target_topk, cons_samples=cons_samples)

    valid = []
    eval_infos = []
    actual_models = []

    for target in targets:
        target_idx = int(target["idx"])
        prompt = build_prompt(q, steps, target_idx, build_feedback(target))
        raw, actual_model = teacher_generate(prompt, model, fallback_model, temperature, top_p, max_tokens)
        actual_models.append(actual_model)
        cands, parse_reason = parse_candidates(raw, allow_local_correct=allow_local_correct)
        eval_infos.append({
            "target_idx": target_idx,
            "target_1based": target_idx + 1,
            "target_score": float(target.get("score", 0.0)),
            "target_words": word_count(steps[target_idx]),
            "parse_reason": parse_reason,
            "raw_preview": raw[:300],
            "n_candidates": len(cands),
        })
        for cand in cands:
            ok, reason, meta = gate_candidate(existing_cot, spans, steps, target_idx, cand)
            sc = candidate_score(target, cand, meta) if ok else -1.0
            eval_infos.append({
                "target_idx": target_idx,
                "target_1based": target_idx + 1,
                "cand_type": cand.get("type"),
                "cand_steps": cand.get("new_steps"),
                "gate_ok": ok,
                "gate_reason": reason,
                "score": sc,
                "meta": meta,
            })
            if ok:
                valid.append((sc, target_idx, cand, meta))

    if valid:
        valid.sort(key=lambda x: x[0], reverse=True)
        best_score, chosen_target_idx, best_cand, best_meta = valid[0]
        fixed_cot, changed_region = apply_candidate_to_text(existing_cot, spans, chosen_target_idx, best_cand)
        changed = fixed_cot != existing_cot
        chosen_type = best_cand.get("type", "keep")
        chosen_steps = best_cand.get("new_steps", [])
        reason = "best_valid_v9_span_candidate"
    else:
        fixed_cot = existing_cot
        changed = False
        chosen_type = "keep"
        chosen_steps = []
        chosen_target_idx = int(targets[0]["idx"]) if targets else -1
        best_score = None
        best_meta = {}
        changed_region = ""
        reason = "no_valid_candidate_keep_original"

    # Recompute spans only for final_n_steps debug; do not use to build fixed_cot.
    final_spans = split_spans(fixed_cot, split_max_steps=split_max_steps)

    before_start = max(0, chosen_target_idx - 1)
    before_end = min(len(steps), chosen_target_idx + 2)
    local_before = "\n---\n".join(steps[before_start:before_end]) if chosen_target_idx >= 0 else ""
    local_after = fixed_cot[max(0, spans[before_start].start if spans else 0): min(len(fixed_cot), (spans[min(before_end-1, len(spans)-1)].end if spans else len(fixed_cot)) + 500)] if chosen_target_idx >= 0 and spans else ""

    debug = {
        "version": "v9_span_preserve_student_signal_v2",
        "requested_fix_model": model,
        "actual_fix_models": actual_models,
        "chosen_target_idx": chosen_target_idx,
        "chosen_target_1based": chosen_target_idx + 1 if chosen_target_idx >= 0 else -1,
        "chosen_candidate_type": chosen_type,
        "chosen_candidate_steps": chosen_steps,
        "chosen_score": best_score,
        "chosen_meta": best_meta,
        "chosen_target_text": steps[chosen_target_idx] if 0 <= chosen_target_idx < len(steps) else "",
        "changed_region": changed_region,
        "local_before": local_before,
        "local_after": local_after,
        "changed": bool(changed),
        "fallback": not bool(changed),
        "reason": reason,
        "proxy_answer": proxy_answer,
        "base_n_steps": len(steps),
        "final_n_steps": len(final_spans),
        "base_words": word_count(existing_cot),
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
    parser.add_argument("--output_jsonl", type=str, default="/data/xzh/gap_repro/data/srft_openr1_math_46k_fixed100_gpt4omini_cot_v9_span_preserve_student_signal_v2.jsonl")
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
    # Kept for compatibility with your old commands; no full-answer truncation is performed.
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

        pbar = tqdm(total=len(futures), desc="Local step fix v9 span-preserve-v2")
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
