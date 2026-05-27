#gap_repro/fix_existing_cot_local_step_v10_gapaware_controller_v2.py
# -*- coding: utf-8 -*-
"""
fix_existing_cot_local_step_v10_gapaware_controller_v2.py

V10 Gap-aware CoT local repair controller, aligned with thesis method.

Pipeline:
1. Student-driven key-step localization.
   For each step s_i, compute three normalized signals:
     O_i: outcome-level importance
     D_i: process-level difficulty
     S_i: structural centrality
   Integrated score:
     R_i = 0.40 * O_i + 0.40 * D_i + 0.20 * S_i

2. Teacher candidate pool generation.
   For top-k hard and important steps, ask teacher to generate multiple structured local edits:
     - pedagogical_rewrite
     - step_split
     - bridge_insert
     - local_clarification
     - local_correction
   The teacher is not asked to rewrite the full CoT.

3. Student-aware multi-stage selection.
   For each candidate, compute:
     A: answer recoverability
     G: local learnability gain
     F: structural fidelity
     C: edit cost
   Final candidate score:
     Q = 0.35 * A + 0.35 * G + 0.20 * F - 0.10 * C

4. Span-level editing.
   Only the chosen span is replaced or a local bridge is inserted. The rest of the CoT is preserved.
"""

import argparse
import json
import math
import os
import re
import time
import threading
from dataclasses import dataclass
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Tuple

from tqdm import tqdm

from llm_api import call_llm
from src.student_scorer import StudentScorer, StudentCfg
from src.step_metrics import analyze_steps_with_student, step_prediction_uncertainty

SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."
VERSION = "v10_gapaware_controller_v2_candidate_pool"

STUDENT = None
STUDENT_LOCK = threading.Lock()

# These names follow the thesis text. Internally, bridge_insert maps to insert_after.
ALLOWED_EDIT_TYPES = {
    "pedagogical_rewrite",
    "step_split",
    "bridge_insert",
    "local_clarification",
    "local_correction",
}

FINAL_CUES = [
    "final answer", "the answer is", "thus the answer", "therefore the answer",
    "hence the answer", "boxed", "\\boxed",
]

# Do not overuse these as hard filters. They are weak down-weights for target selection.
SETUP_CUES = [
    "we are given", "given the", "define variables", "identify", "understanding",
    "configuration", "the following data", "we will follow", "list the",
]

GENERIC_LOW_VALUE_PATTERNS = [
    r"^this means (that )?(we|the)",
    r"^thus,? we can see",
    r"^now we (compute|calculate|find|solve)",
    r"^next,? we (compute|calculate|find|solve)",
    r"^we can proceed",
    r"^this gives us the standard form",
    r"^the theorem applies",
]


# -----------------------------
# JSONL IO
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
# Text utilities
# -----------------------------
def normalize_text(s: str) -> str:
    s = (s or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    s = re.sub(r"\n{4,}", "\n\n\n", s)
    return s


def extract_existing_cot(item: Dict[str, Any]) -> str:
    ans = str(item.get("answer", "") or "").strip()
    if ans:
        return normalize_text(ans)

    txt = str(item.get("text", "") or "")
    marker = "<|im_start|>assistant"
    if marker in txt:
        tail = txt[txt.find(marker) + len(marker):].strip()
        if tail.startswith("Answer:"):
            tail = tail[len("Answer:"):].strip()
        return normalize_text(tail)
    return ""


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


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text or ""))


def has_boxed(text: str) -> bool:
    return bool(re.search(r"\\boxed\s*\{", text or ""))


def extract_last_boxed(text: str) -> str:
    ms = re.findall(r"\\boxed\s*\{([\s\S]*?)\}", text or "")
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
    score += text.count("=") * 2
    score += text.count("\\implies") * 2
    score += text.count("\\equiv") * 2
    score += text.count("\\frac")
    score += text.count("\\sqrt")
    score += text.count("\\binom")
    return int(score)


def equation_count(text: str) -> int:
    t = text or ""
    return len([seg for seg in re.split(r"[\n.;。；]", t) if "=" in seg or "\\implies" in seg or "\\equiv" in seg])


def transition_count(text: str) -> int:
    low = (text or "").lower()
    return len(re.findall(r"\b(thus|therefore|hence|so|since|because|then|substitute|rearrange|simplify|expand|combine|solve|derive|implies)\b", low))


def plain_for_sim(text: str) -> str:
    t = (text or "").lower().replace("\\", "")
    t = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def text_sim(a: str, b: str) -> float:
    aa = plain_for_sim(a)
    bb = plain_for_sim(b)
    if not aa or not bb:
        return 0.0
    return SequenceMatcher(None, aa, bb).ratio()


def content_tokens(text: str) -> List[str]:
    toks = re.findall(r"[a-zA-Z0-9]+", plain_for_sim(text))
    stop = {
        "the","a","an","we","can","to","of","and","or","in","for","this","that","is","are","be","as","by","from",
        "then","now","it","with","will","our","use","using","get","find","have","has","into","gives","means"
    }
    return [t for t in toks if t not in stop and len(t) > 1]


def content_overlap_ratio(a: str, b: str) -> float:
    aa, bb = set(content_tokens(a)), set(content_tokens(b))
    if not aa or not bb:
        return 0.0
    return len(aa & bb) / max(1, min(len(aa), len(bb)))


def has_corrupted_latex(text: str) -> bool:
    t = text or ""
    if "\x0c" in t or "\u000c" in t or "" in t:
        return True
    if any(x in t for x in ["rac{", " imes", "\\ 4 \\", "\\ "]):
        return True
    if t.count("\\[") != t.count("\\]"):
        return True
    if t.count("$$") % 2 != 0:
        return True
    if abs(t.count("{") - t.count("}")) >= 3:
        return True
    return False


def extract_equationish_units(text: str) -> List[str]:
    t = normalize_text(text)
    units = []
    units += re.findall(r"\\\((.*?)\\\)", t, flags=re.S)
    units += re.findall(r"\\\[(.*?)\\\]", t, flags=re.S)
    for seg in re.split(r"[\n.;。；]", t):
        if "=" in seg or "\\equiv" in seg or "\\implies" in seg:
            units.append(seg)
    out = []
    for u in units:
        u = re.sub(r"\s+", " ", u).strip()
        if 6 <= len(u) <= 260:
            out.append(u)
    return out


def units_appear_in_text(cand_text: str, text: str) -> bool:
    cp = plain_for_sim(cand_text)
    tp = plain_for_sim(text)
    if len(cp) >= 26 and cp in tp:
        return True
    for u in extract_equationish_units(cand_text):
        up = plain_for_sim(u)
        if len(up) >= 14 and up in tp:
            return True
    return False


def looks_like_generic_filler(text: str) -> bool:
    low = plain_for_sim(text)
    wc = word_count(text)
    anchors = count_math_anchors(text)
    if wc < 5:
        return True
    for pat in GENERIC_LOW_VALUE_PATTERNS:
        if re.search(pat, low) and anchors < 4 and equation_count(text) == 0:
            return True
    if low.startswith(("this means", "thus", "therefore", "now", "next")) and anchors < 3 and equation_count(text) == 0:
        return True
    return False


@dataclass
class Span:
    idx: int
    start: int
    end: int
    text: str


# -----------------------------
# Offset-preserving span split
# -----------------------------
def _is_step_header_line(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    if re.match(r"^#{1,4}\s*(?:Step\s*)?\d+\b", s, flags=re.I):
        return True
    if re.match(r"^#{1,4}\s*Step\s*\d+\s*[:.\-]", s, flags=re.I):
        return True
    if re.match(r"^\d+\s*[\.)]\s*\*\*[^*]{2,120}\*\*\s*:?", s):
        return True
    if re.match(r"^\d+\s*[\.)]\s*(?:Step\s*)?[A-Z][^\n]{2,120}:\s*$", s):
        return True
    if re.match(r"^Step\s*\d+\s*[:.\-]", s, flags=re.I):
        return True
    return False


def _line_boundaries(text: str) -> List[Tuple[int, int, str]]:
    out = []
    pos = 0
    for line in text.splitlines(True):
        out.append((pos, pos + len(line), line))
        pos += len(line)
    if not out and text:
        out.append((0, len(text), text))
    return out


def split_spans(text: str, max_spans: int = 40) -> List[Span]:
    original = text or ""
    if not original.strip():
        return []

    lines = _line_boundaries(original)
    header_starts = []
    for start, _end, line in lines:
        if _is_step_header_line(line):
            header_starts.append(start)

    spans: List[Tuple[int, int]] = []
    if len(header_starts) >= 2:
        if header_starts[0] > 0 and original[:header_starts[0]].strip():
            spans.append((0, header_starts[0]))
        for i, st in enumerate(header_starts):
            en = header_starts[i + 1] if i + 1 < len(header_starts) else len(original)
            if original[st:en].strip():
                spans.append((st, en))
    else:
        starts = [0]
        for m in re.finditer(r"\n\s*\n", original):
            starts.append(m.end())
        starts = sorted(set(starts))
        for i, st in enumerate(starts):
            en = starts[i + 1] if i + 1 < len(starts) else len(original)
            if original[st:en].strip():
                spans.append((st, en))

        if len(spans) < 3:
            starts2 = [0]
            for m in re.finditer(r"(?<=[.!?。！？])\s+(?=[A-Z0-9\\])", original):
                starts2.append(m.end())
            starts2 = sorted(set(starts2))
            spans = []
            for i, st in enumerate(starts2):
                en = starts2[i + 1] if i + 1 < len(starts2) else len(original)
                if original[st:en].strip():
                    spans.append((st, en))

    # Merge very small fragments, but do not merge final answer into previous if boxed.
    merged: List[Tuple[int, int]] = []
    for st, en in spans:
        seg = original[st:en]
        if merged and word_count(seg) < 10 and not has_boxed(seg):
            pst, _ = merged[-1]
            merged[-1] = (pst, en)
        else:
            merged.append((st, en))

    while len(merged) > max_spans:
        lengths = [(i, word_count(original[st:en])) for i, (st, en) in enumerate(merged)]
        lengths.sort(key=lambda x: x[1])
        did = False
        for i, _ in lengths:
            if i < len(merged) - 1:
                st, _en = merged[i]
                _st2, en2 = merged[i + 1]
                merged[i:i+2] = [(st, en2)]
                did = True
                break
            elif i > 0:
                st0, _en0 = merged[i - 1]
                _st, en = merged[i]
                merged[i-1:i+1] = [(st0, en)]
                did = True
                break
        if not did:
            break

    out: List[Span] = []
    for st, en in merged:
        txt = original[st:en].strip("\n")
        if txt.strip():
            out.append(Span(idx=len(out), start=st, end=en, text=txt))
    return out


def span_texts(spans: List[Span]) -> List[str]:
    return [s.text for s in spans]


def join_for_student(xs: List[Any]) -> str:
    texts = []
    for x in xs:
        texts.append(x.text.strip() if isinstance(x, Span) else str(x).strip())
    return "\n".join([x for x in texts if x]).strip()


# -----------------------------
# Student scorer and gap-aware target localization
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


def is_final_span(text: str) -> bool:
    low = (text or "").lower()
    return has_boxed(text) or any(c in low for c in FINAL_CUES)


def setup_penalty(text: str, idx: int, n: int) -> float:
    """Soft penalty, not a hard filter. Some setup spans can be mathematically central."""
    low = plain_for_sim(text)
    wc = word_count(text)
    anchors = count_math_anchors(text)
    penalty = 0.0
    if idx <= 1 and any(c in low for c in ["we are given", "given", "define", "identify", "configuration", "we will follow"]):
        penalty += 0.18
    if idx <= 1 and wc >= 50 and anchors <= 8:
        penalty += 0.18
    if any(c in low for c in ["list the prices", "the following data", "we need to determine"]):
        penalty += 0.12
    return penalty


def has_reasoning_signal(text: str) -> bool:
    low = (text or "").lower()
    return (
        count_math_anchors(text) >= 3 or equation_count(text) >= 1 or
        any(x in low for x in ["substitute", "rearrang", "simplif", "therefore", "thus", "hence", "so", "solve", "derive", "implies", "since"])
    )


def minmax(values: List[float]) -> List[float]:
    if not values:
        return []
    mn, mx = min(values), max(values)
    if mx - mn < 1e-9:
        return [0.5 for _ in values]
    return [(v - mn) / (mx - mn + 1e-9) for v in values]


def structural_raw_score(text: str) -> float:
    wc = max(1, word_count(text))
    anchors = count_math_anchors(text)
    eqs = equation_count(text)
    trans = transition_count(text)
    density = anchors / math.sqrt(wc)
    long_dense = min(wc / 80.0, 1.5) if anchors >= 4 else 0.0
    return 0.45 * math.log1p(anchors) + 0.35 * math.log1p(eqs) + 0.25 * math.log1p(trans) + 0.18 * density + 0.15 * long_dense


def compute_gapaware_targets(
    student: StudentScorer,
    question: str,
    spans: List[Span],
    gold_answer: str,
    topk: int,
    cons_samples: int = 0,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    texts = span_texts(spans)
    n = len(texts)
    if not texts:
        return [], []

    try:
        with STUDENT_LOCK:
            step_infos = analyze_steps_with_student(student, question, texts, gold_answer, cons_samples=cons_samples)
    except Exception as e:
        step_infos = []

    rows: List[Dict[str, Any]] = []
    o_raws: List[float] = []
    d_raws: List[float] = []
    s_raws: List[float] = []

    for i, text in enumerate(texts):
        info = step_infos[i] if i < len(step_infos) else {}
        delta = float(info.get("delta_ans_ppl", 0.0) or 0.0)
        step_ppl = float(info.get("step_ppl", 1.0) or 1.0)
        entropy = float(info.get("step_entropy", 0.0) or 0.0)
        margin = float(info.get("step_margin", 0.0) or 0.0)
        jump = float(info.get("jump_score", 0.0) or 0.0)
        tok_len = int(info.get("token_len", word_count(text)) or word_count(text))

        # O: outcome-level signal. A step is important if it changes answer recoverability.
        # Positive delta means adding this step improves answer PPL. Negative large magnitude may mean a confusing step.
        o_raw = max(0.0, delta) + 0.25 * abs(min(0.0, delta))

        # D: process difficulty. High PPL/entropy/jump, low margin, and long dense step increase difficulty.
        d_raw = 0.42 * math.log(max(1.0, step_ppl)) + 0.25 * entropy + 0.25 * jump - 0.12 * margin + 0.08 * math.log(max(1, tok_len))

        # S: structural centrality.
        s_raw = structural_raw_score(text)

        rows.append({
            "idx": i,
            "text": text,
            "step_info": info,
            "O_raw": float(o_raw),
            "D_raw": float(d_raw),
            "S_raw": float(s_raw),
        })
        o_raws.append(float(o_raw))
        d_raws.append(float(d_raw))
        s_raws.append(float(s_raw))

    o_norm = minmax(o_raws)
    d_norm = minmax(d_raws)
    s_norm = minmax(s_raws)

    candidates = []
    for i, r in enumerate(rows):
        text = r["text"]
        final_pen = 1.0 if is_final_span(text) else 0.0
        reason_pen = 0.0 if has_reasoning_signal(text) else 0.20
        soft_setup_pen = setup_penalty(text, i, n)
        pos_pen = 0.12 if i >= n - 1 else 0.0
        # Thesis formula with soft practical penalties.
        R = 0.40 * o_norm[i] + 0.40 * d_norm[i] + 0.20 * s_norm[i]
        R_adj = R - final_pen - soft_setup_pen - reason_pen - pos_pen
        r.update({
            "O": float(o_norm[i]),
            "D": float(d_norm[i]),
            "S": float(s_norm[i]),
            "R": float(R),
            "R_adj": float(R_adj),
            "penalty": float(final_pen + soft_setup_pen + reason_pen + pos_pen),
        })
        # only hard skip final answer. Other spans may still be considered if student says they are critical.
        if not is_final_span(text) and R_adj > -0.05:
            candidates.append(r)

    candidates.sort(key=lambda x: x["R_adj"], reverse=True)
    return candidates[:max(1, topk)], rows


def build_student_feedback(target: Dict[str, Any]) -> str:
    info = target.get("step_info", {}) or {}
    return (
        f"- integrated_R={float(target.get('R', 0.0)):.4f}\n"
        f"- adjusted_R={float(target.get('R_adj', 0.0)):.4f}\n"
        f"- outcome_signal_O={float(target.get('O', 0.0)):.4f}\n"
        f"- difficulty_signal_D={float(target.get('D', 0.0)):.4f}\n"
        f"- structural_signal_S={float(target.get('S', 0.0)):.4f}\n"
        f"- step_ppl={float(info.get('step_ppl', 1.0) or 1.0):.4f}\n"
        f"- step_entropy={float(info.get('step_entropy', 0.0) or 0.0):.4f}\n"
        f"- step_margin={float(info.get('step_margin', 0.0) or 0.0):.4f}\n"
        f"- delta_ans_ppl={float(info.get('delta_ans_ppl', 0.0) or 0.0):.4f}\n"
        f"- jump_score={float(info.get('jump_score', 0.0) or 0.0):.4f}"
    )


# -----------------------------
# Teacher candidate pool
# -----------------------------
def build_v10_prompt(question: str, spans: List[Span], targets: List[Dict[str, Any]]) -> str:
    # Provide enough local context but not the full solution if long.
    target_blocks = []
    for rank, t in enumerate(targets, start=1):
        idx = int(t["idx"])
        prev_text = "\n\n".join([f"[Chunk {i+1}]\n{spans[i].text}" for i in range(max(0, idx - 2), idx)]) or "(empty)"
        next_text = "\n\n".join([f"[Chunk {i+1}]\n{spans[i].text}" for i in range(idx + 1, min(len(spans), idx + 3))]) or "(empty)"
        target_blocks.append(f"""
TARGET {rank}
chunk_index_1based: {idx + 1}
student_score:
{build_student_feedback(t)}

previous_context:
{prev_text}

target_chunk:
{spans[idx].text}

next_context:
{next_text}
""".strip())

    return f"""
You are the Controller/Teacher editor in a student-aware math CoT repair pipeline.

The student model has identified the following chunks as difficult and important. Your job is to propose a diverse candidate pool of LOCAL edits. The goal is not to make the solution prettier. The goal is to make the selected hard step easier for the student model to learn while preserving the original solution path.

Problem:
{question}

Student-selected target regions:
{chr(10).join(target_blocks)}

Generate 3 to 5 candidates for EACH target. The student has already marked these chunks as difficult, so do not default to keep. For every target, include at least one pedagogical_rewrite candidate and at least one step_split or bridge_insert candidate unless it is mathematically unsafe.

Allowed edit types:
- pedagogical_rewrite: replace the target chunk with a clearer version of the same reasoning. Prefer this when the target contains compressed algebra/logical jumps.
- step_split: replace the target chunk by splitting one dense step into two or three smaller executable substeps. Preserve the original heading/numbering if present.
- bridge_insert: insert one bridge AFTER the target chunk, only when the transition from target to next chunk is abrupt.
- local_clarification: replace the target chunk with a version that clarifies variables, substitutions, or notation.
- local_correction: replace the target chunk only if there is a small local mathematical mistake that can be safely corrected without changing the final answer.

Candidate rules:
- Every candidate must address a concrete issue in the selected target.
- Prefer formulas, substitutions, algebraic transformations, or explicit variable relations over generic prose.
- Do not add filler like "This means...", "Thus, we can see...", "Now we compute...". A candidate must contain a concrete mathematical operation, variable relation, substitution, or clearer decomposed reasoning.
- Do not repeat the target or next chunk.
- Do not use a result that first appears in later chunks.
- Do not rewrite unrelated chunks.
- Do not change the final answer.
- Keep LaTeX valid and avoid unicode math such as √; use \\sqrt{{}}.

Return valid JSON only:
{{
  "candidates": [
    {{
      "target_rank": 1,
      "chunk_index_1based": 3,
      "type": "pedagogical_rewrite | step_split | bridge_insert | local_clarification | local_correction",
      "original_issue": "specific learning obstacle in the target",
      "text": "replacement target text, or bridge text if type is bridge_insert",
      "why_better": "why this helps the student model learn",
      "risk_check": {{
        "uses_future_information": false,
        "repeats_target_or_next": false,
        "changes_final_answer": false
      }}
    }}
  ]
}}
No markdown fences.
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
    if last_err is not None:
        raise last_err
    return "", model


def _extract_json_object(raw: str) -> str:
    txt = (raw or "").strip()
    txt = re.sub(r"^```(?:json)?\s*", "", txt, flags=re.I).strip()
    txt = re.sub(r"\s*```$", "", txt).strip()
    m = re.search(r"\{[\s\S]*\}", txt)
    return m.group(0) if m else txt


def normalize_teacher_candidate(c: Dict[str, Any], raw: str, target_rank_map: Dict[int, int], index_map: Dict[int, int]) -> Optional[Dict[str, Any]]:
    typ = str(c.get("type", "")).strip()
    if typ in {"rewrite_target", "target_rewrite"}:
        typ = "pedagogical_rewrite"
    if typ in {"insert_after"}:
        typ = "bridge_insert"
    if typ not in ALLOWED_EDIT_TYPES:
        return None

    text = c.get("text", c.get("revised_text", c.get("insert_text", "")))
    if isinstance(text, list):
        text = "\n".join([str(x).strip() for x in text if str(x).strip()])
    text = normalize_text(str(text or ""))
    if not text:
        return None

    target_idx = None
    try:
        tr = int(c.get("target_rank", 0))
        if tr in target_rank_map:
            target_idx = target_rank_map[tr]
    except Exception:
        pass
    try:
        ci = int(c.get("chunk_index_1based", 0))
        if ci in index_map:
            target_idx = index_map[ci]
    except Exception:
        pass
    if target_idx is None:
        return None

    return {
        "target_idx": int(target_idx),
        "edit_type": typ,
        "text": text,
        "original_issue": normalize_text(str(c.get("original_issue", ""))),
        "why_better": normalize_text(str(c.get("why_better", ""))),
        "risk_check": c.get("risk_check", {}) if isinstance(c.get("risk_check", {}), dict) else {},
        "raw": raw[:1200],
    }


def parse_teacher_candidates(raw: str, targets: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    target_rank_map = {rank + 1: int(t["idx"]) for rank, t in enumerate(targets)}
    index_map = {int(t["idx"]) + 1: int(t["idx"]) for t in targets}
    try:
        obj = json.loads(_extract_json_object(raw))
    except Exception:
        return []
    arr = obj.get("candidates", [])
    if not isinstance(arr, list):
        return []
    out: List[Dict[str, Any]] = []
    for c in arr:
        if not isinstance(c, dict):
            continue
        nc = normalize_teacher_candidate(c, raw, target_rank_map, index_map)
        if nc is None:
            continue
        # Deduplicate within same target.
        if any(nc["target_idx"] == x["target_idx"] and text_sim(nc["text"], x["text"]) > 0.88 for x in out):
            continue
        out.append(nc)
    return out[:max(8, len(targets) * 6)]


# -----------------------------
# Apply candidates and score
# -----------------------------
def extract_step_heading_and_body(seg: str) -> Tuple[str, str]:
    s = seg or ""
    m = re.match(r"^(\s*\d+\s*[\.)]\s*\*\*[^\n*]{2,120}\*\*:?\s*\n)", s)
    if m:
        return m.group(1), s[m.end():]
    m = re.match(r"^(\s*#{1,4}\s*(?:Step\s*)?\d+[^\n]*\n)", s, flags=re.I)
    if m:
        return m.group(1), s[m.end():]
    return "", s


def preserve_heading_if_needed(original_segment: str, revised: str) -> str:
    heading, _body = extract_step_heading_and_body(original_segment)
    revised = revised.strip()
    if not heading:
        return revised
    if revised.startswith(heading.strip()):
        return revised
    first = revised.splitlines()[0] if revised.splitlines() else ""
    if not _is_step_header_line(first):
        return heading.rstrip() + "\n" + revised
    return revised


def candidate_to_operation(c: Dict[str, Any]) -> str:
    return "insert_after" if c.get("edit_type") == "bridge_insert" else "rewrite_target"


def apply_candidate(original: str, spans: List[Span], cand: Dict[str, Any]) -> Tuple[str, str, str]:
    target_idx = int(cand["target_idx"])
    span = spans[target_idx]
    orig_seg = original[span.start:span.end]
    op = candidate_to_operation(cand)
    txt = cand.get("text", "").strip()

    if op == "rewrite_target":
        revised = preserve_heading_if_needed(orig_seg.strip("\n"), txt)
        leading = re.match(r"^\s*", orig_seg).group(0)
        trailing = re.search(r"\s*$", orig_seg).group(0)
        changed_region = leading + revised.strip() + trailing
        fixed = original[:span.start] + changed_region + original[span.end:]
        return fixed, changed_region, op

    changed_region = "\n\n" + txt + "\n"
    fixed = original[:span.end] + changed_region + original[span.end:]
    return fixed, changed_region, op


def compute_structural_fidelity(original: str, fixed: str, target: str, changed_region: str, op: str) -> float:
    if has_boxed(original) and not has_boxed(fixed):
        return 0.0
    ob, fb = extract_last_boxed(original), extract_last_boxed(fixed)
    if ob and fb and ob != fb:
        return 0.0
    if has_corrupted_latex(changed_region):
        return 0.0
    if len(fixed) > max(int(len(original) * 1.25), len(original) + 700):
        return 0.25

    if op == "rewrite_target":
        target_anchors = max(1, count_math_anchors(target))
        changed_anchors = count_math_anchors(changed_region)
        anchor_keep = min(1.0, changed_anchors / target_anchors)
        sim = text_sim(target, changed_region)
        # Too similar = no improvement, too different = structural risk. Middle similarity is best.
        sim_score = 1.0 - min(1.0, abs(sim - 0.72) / 0.55)
        length_ratio = word_count(changed_region) / max(1, word_count(target))
        len_score = 1.0 - min(1.0, abs(length_ratio - 1.05) / 1.2)
        return max(0.0, min(1.0, 0.45 * anchor_keep + 0.35 * sim_score + 0.20 * len_score))

    # bridge insert
    changed_anchors = count_math_anchors(changed_region)
    concrete = 1.0 if (changed_anchors >= 3 or equation_count(changed_region) >= 1 or transition_count(changed_region) >= 1) else 0.45
    cost = min(1.0, word_count(changed_region) / 80.0)
    return max(0.0, min(1.0, 0.75 * concrete + 0.25 * (1.0 - 0.35 * cost)))


def compute_edit_cost(target: str, changed_region: str, op: str) -> float:
    tw = max(1, word_count(target))
    cw = max(1, word_count(changed_region))
    if op == "insert_after":
        return min(1.0, cw / max(20.0, tw * 0.8))
    return min(1.0, abs(cw - tw) / max(20.0, tw) + 0.10 * (1.0 - text_sim(target, changed_region)))


def local_prefilter(original: str, spans: List[Span], cand: Dict[str, Any], fixed: str, changed_region: str, op: str) -> Tuple[bool, str, Dict[str, Any]]:
    target_idx = int(cand["target_idx"])
    target = spans[target_idx].text
    next_text = spans[target_idx + 1].text if target_idx + 1 < len(spans) else ""
    suffix = original[spans[target_idx].end:]
    risk = cand.get("risk_check", {}) or {}
    meta = {
        "op": op,
        "edit_type": cand.get("edit_type"),
        "target_words": word_count(target),
        "changed_words": word_count(changed_region),
        "target_anchors": count_math_anchors(target),
        "changed_anchors": count_math_anchors(changed_region),
        "teacher_issue": cand.get("original_issue", ""),
        "teacher_why": cand.get("why_better", ""),
        "teacher_risk": risk,
    }

    if not changed_region.strip() or fixed == original:
        return False, "no_actual_change", meta
    if is_final_span(target):
        return False, "target_is_final", meta
    if risk.get("uses_future_information") is True or risk.get("changes_final_answer") is True:
        return False, "teacher_risk_check_failed", meta
    if has_corrupted_latex(changed_region):
        return False, "corrupted_latex", meta
    if has_boxed(original) and not has_boxed(fixed):
        return False, "lost_boxed", meta
    if extract_last_boxed(original) and extract_last_boxed(fixed) and extract_last_boxed(original) != extract_last_boxed(fixed):
        return False, "boxed_changed", meta
    if len(fixed) > max(int(len(original) * 1.25), len(original) + 700):
        return False, "fixed_too_long", meta
    if looks_like_generic_filler(changed_region):
        return False, "generic_filler", meta

    if op == "insert_after":
        if text_sim(changed_region, target) >= 0.86 or (units_appear_in_text(changed_region, target) and content_overlap_ratio(changed_region, target) >= 0.75):
            return False, "insert_repeats_target", meta
        if text_sim(changed_region, next_text) >= 0.82 or units_appear_in_text(changed_region, next_text):
            return False, "insert_repeats_next", meta
        cp = plain_for_sim(changed_region)
        sp = plain_for_sim(suffix)
        pp = plain_for_sim(original[:spans[target_idx].end])
        if len(cp) >= 35 and cp in sp and cp not in pp:
            return False, "future_leak_exact", meta
    else:
        tw, cw = word_count(target), word_count(changed_region)
        if tw >= 35 and cw < max(18, int(0.50 * tw)):
            return False, "rewrite_too_short", meta
        if count_math_anchors(target) >= 8 and count_math_anchors(changed_region) < max(3, int(0.50 * count_math_anchors(target))):
            return False, "rewrite_loses_math", meta
        if text_sim(target, changed_region) >= 0.985:
            return False, "rewrite_no_change", meta

    return True, "prefilter_ok", meta


# -----------------------------
# Student scoring for Q
# -----------------------------
def score_answer_loss(student: StudentScorer, question: str, reasoning: str, answer: str) -> Dict[str, float]:
    with STUDENT_LOCK:
        return student.score_answer(question, reasoning, answer)


def score_step_loss(student: StudentScorer, question: str, prev_steps: List[str], curr_step: str, max_source_len: int, max_target_len: int) -> Dict[str, float]:
    with STUDENT_LOCK:
        return step_prediction_uncertainty(
            student,
            question,
            prev_steps,
            curr_step,
            max_source_len=max_source_len,
            max_target_len=max_target_len,
        )


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def answer_recoverability_score(base_loss: float, fixed_loss: float, tolerance: float) -> Tuple[float, float]:
    delta = base_loss - fixed_loss
    if delta >= 0:
        return 1.0, delta
    # Smoothly decay inside tolerance, strongly penalize beyond tolerance.
    return clamp01(1.0 + delta / max(1e-6, tolerance)), delta


def learnability_gain_score(local_delta: float, tolerance: float) -> float:
    # Positive local_delta means easier. Neutral gets moderate score, worse decays.
    if local_delta >= 0.08:
        return 1.0
    if local_delta >= 0.02:
        return 0.75 + 0.25 * (local_delta - 0.02) / 0.06
    if local_delta >= 0.0:
        return 0.58 + 0.17 * (local_delta / 0.02)
    return clamp01(0.58 + local_delta / max(1e-6, tolerance))


def student_candidate_metrics(
    student: StudentScorer,
    question: str,
    proxy_answer: str,
    original: str,
    fixed: str,
    spans: List[Span],
    target_idx: int,
    op: str,
    changed_region: str,
    max_source_len: int,
    max_target_len: int,
    answer_loss_tolerance: float,
    local_loss_tolerance: float,
) -> Dict[str, Any]:
    base_ans = score_answer_loss(student, question, original, proxy_answer)
    fixed_ans = score_answer_loss(student, question, fixed, proxy_answer)
    base_loss = float(base_ans.get("loss", 0.0))
    fixed_loss = float(fixed_ans.get("loss", 0.0))
    A, ans_delta = answer_recoverability_score(base_loss, fixed_loss, answer_loss_tolerance)

    texts = span_texts(spans)
    prev_old = texts[:target_idx]
    target_old = spans[target_idx].text
    old_step = score_step_loss(student, question, prev_old, target_old, max_source_len, max_target_len)
    old_step_loss = float(old_step.get("step_loss", 0.0))

    local_delta = 0.0
    local_kind = "target_rewrite"
    extra: Dict[str, Any] = {}

    if op == "rewrite_target":
        new_spans = split_spans(fixed, max_spans=max(40, len(spans) + 8))
        new_target = new_spans[target_idx].text if target_idx < len(new_spans) else changed_region.strip()
        new_step = score_step_loss(student, question, prev_old, new_target, max_source_len, max_target_len)
        new_step_loss = float(new_step.get("step_loss", 0.0))
        local_delta = old_step_loss - new_step_loss
        extra.update({"new_step_loss": new_step_loss, "new_step_ppl": float(new_step.get("step_ppl", 1.0))})
    else:
        if target_idx + 1 < len(texts):
            next_step = texts[target_idx + 1]
            before_next = score_step_loss(student, question, texts[:target_idx + 1], next_step, max_source_len, max_target_len)
            after_next = score_step_loss(student, question, texts[:target_idx + 1] + [changed_region.strip()], next_step, max_source_len, max_target_len)
            before_loss = float(before_next.get("step_loss", 0.0))
            after_loss = float(after_next.get("step_loss", 0.0))
            local_delta = before_loss - after_loss
            local_kind = "next_after_bridge"
            extra.update({"before_next_loss": before_loss, "after_next_loss": after_loss})
        else:
            ins = score_step_loss(student, question, texts[:target_idx + 1], changed_region.strip(), max_source_len, max_target_len)
            local_kind = "insert_step_only"
            extra.update({"inserted_step_loss": float(ins.get("step_loss", 0.0))})

    G = learnability_gain_score(local_delta, local_loss_tolerance)
    return {
        "A": float(A),
        "G": float(G),
        "base_answer_loss": base_loss,
        "fixed_answer_loss": fixed_loss,
        "ans_delta_loss": float(ans_delta),
        "base_answer_ppl": float(base_ans.get("ppl", 1.0)),
        "fixed_answer_ppl": float(fixed_ans.get("ppl", 1.0)),
        "old_step_loss": old_step_loss,
        "old_step_ppl": float(old_step.get("step_ppl", 1.0)),
        "local_delta_loss": float(local_delta),
        "local_kind": local_kind,
        "answer_safe": bool(A >= 0.20),
        "local_safe": bool(local_delta >= -local_loss_tolerance),
        "local_better": bool(local_delta > 0.015),
        "answer_better": bool(ans_delta > 0.015),
        **extra,
    }


def q_score(A: float, G: float, F: float, C: float) -> float:
    return float(0.35 * A + 0.35 * G + 0.20 * F - 0.10 * C)


def accept_candidate(Q: float, A: float, G: float, F: float, C: float, op: str, edit_type: str, min_q: float = 0.18) -> bool:
    # V10-v2: the student-selected target already indicates a learning bottleneck.
    # Do not require noisy local PPL to strictly improve for every useful edit.
    if A < 0.08 or F < 0.25:
        return False
    if C > 0.98 and Q < 0.32:
        return False
    if op == "insert_after" and G < 0.28 and A < 0.55:
        return False
    if op == "rewrite_target" and G < 0.24 and A < 0.45:
        return False
    return Q >= min_q


def get_local_window(original: str, spans: List[Span], target_idx: int, radius: int = 1) -> str:
    left = spans[max(0, target_idx - radius)].start
    right = spans[min(len(spans) - 1, target_idx + radius)].end
    return original[left:right].strip()


# -----------------------------
# Process one sample
# -----------------------------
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
    answer_loss_tolerance: float,
    local_loss_tolerance: float,
    min_q: float,
) -> Dict[str, Any]:
    question = str(item.get("question", "")).strip()
    existing_cot = extract_existing_cot(item)
    if not question or not existing_cot:
        raise ValueError("missing question or existing CoT")

    spans = split_spans(existing_cot, max_spans=max(18, split_max_steps * 3))
    if len(spans) < 2:
        dbg = {
            "version": VERSION,
            "changed": False,
            "reason": "too_few_spans",
            "base_n_steps": len(spans),
            "final_n_steps": len(spans),
            "base_words": word_count(existing_cot),
            "final_words": word_count(existing_cot),
        }
        return build_train_record(item, existing_cot, dbg)

    proxy_answer = str(item.get("gold_answer", "") or item.get("final_answer", "") or "").strip()
    if not proxy_answer:
        proxy_answer = extract_proxy_final_answer(existing_cot)

    student = get_student(student_model_path, student_device, student_dtype, student_max_source_len, student_max_target_len)
    targets, all_step_scores = compute_gapaware_targets(student, question, spans, proxy_answer, topk=target_topk, cons_samples=cons_samples)

    eval_infos: List[Dict[str, Any]] = []
    valid: List[Tuple[float, Dict[str, Any], int, str, str, Dict[str, Any], Dict[str, Any], str]] = []
    backup_valid: List[Tuple[float, Dict[str, Any], int, str, str, Dict[str, Any], Dict[str, Any], str]] = []
    actual_model_used = model

    if targets:
        prompt = build_v10_prompt(question, spans, targets)
        raw, actual_model_used = teacher_generate(prompt, model, fallback_model, temperature, top_p, max_tokens)
        candidates = parse_teacher_candidates(raw, targets)

        # If the batch prompt under-generates, ask each top target separately.
        # This prevents the controller from silently degenerating into all-keep.
        if len(candidates) < max(2, len(targets) * 2):
            for t in targets:
                try:
                    single_prompt = build_v10_prompt(question, spans, [t])
                    raw_single, used_single = teacher_generate(single_prompt, model, fallback_model, temperature, top_p, max_tokens)
                    actual_model_used = used_single or actual_model_used
                    extra = parse_teacher_candidates(raw_single, [t])
                    for c in extra:
                        if not any(c["target_idx"] == old.get("target_idx") and text_sim(c["text"], old.get("text", "")) > 0.88 for old in candidates):
                            candidates.append(c)
                    if len(candidates) >= len(targets) * 4:
                        break
                except Exception:
                    pass
    else:
        raw = ""
        candidates = []

    for cand_id, cand in enumerate(candidates):
        tidx = int(cand["target_idx"])
        target_lookup = next((t for t in targets if int(t["idx"]) == tidx), {"R_adj": 0.0, "R": 0.0})
        fixed, changed_region, op = apply_candidate(existing_cot, spans, cand)
        pre_ok, pre_reason, pre_meta = local_prefilter(existing_cot, spans, cand, fixed, changed_region, op)
        info = {
            "candidate_id": cand_id,
            "target_idx": tidx,
            "target_1based": tidx + 1,
            "target_R": float(target_lookup.get("R", 0.0)),
            "target_R_adj": float(target_lookup.get("R_adj", 0.0)),
            "edit_type": cand.get("edit_type"),
            "operation": op,
            "teacher_issue": cand.get("original_issue", ""),
            "teacher_why": cand.get("why_better", ""),
            "teacher_text_preview": cand.get("text", "")[:360],
            "prefilter_ok": pre_ok,
            "prefilter_reason": pre_reason,
            **pre_meta,
        }
        if not pre_ok:
            eval_infos.append(info)
            continue

        student_metrics = student_candidate_metrics(
            student,
            question,
            proxy_answer,
            existing_cot,
            fixed,
            spans,
            tidx,
            op,
            changed_region,
            student_max_source_len,
            student_max_target_len,
            answer_loss_tolerance,
            local_loss_tolerance,
        )
        F = compute_structural_fidelity(existing_cot, fixed, spans[tidx].text, changed_region, op)
        C = compute_edit_cost(spans[tidx].text, changed_region, op)
        A = float(student_metrics["A"])
        G = float(student_metrics["G"])
        Q = q_score(A, G, F, C)
        ok = accept_candidate(Q, A, G, F, C, op, str(cand.get("edit_type")), min_q=min_q)
        reason = "accepted_by_Q" if ok else "rejected_by_Q"

        info.update({
            "A_answer_recoverability": A,
            "G_learnability_gain": G,
            "F_structural_fidelity": float(F),
            "C_edit_cost": float(C),
            "Q": float(Q),
            "verify_ok": ok,
            "verify_reason": reason,
            **student_metrics,
        })
        eval_infos.append(info)
        if ok:
            valid.append((Q, cand, tidx, op, changed_region, pre_meta, student_metrics, fixed))
        elif A >= 0.12 and F >= 0.35 and Q >= max(0.10, min_q - 0.08):
            backup_valid.append((Q, cand, tidx, op, changed_region, pre_meta, student_metrics, fixed))

    selection_pool = valid if valid else backup_valid
    if selection_pool:
        selection_pool.sort(key=lambda x: x[0], reverse=True)
        best_Q, best_cand, chosen_idx, op, changed_region, pre_meta, student_metrics, fixed_cot = selection_pool[0]
        changed = True
        reason = "v10_gapaware_Q_selected" if valid else "v10_gapaware_backup_safe_selected"
        chosen_type = str(best_cand.get("edit_type"))
        chosen_meta = {
            "candidate": best_cand,
            "prefilter": pre_meta,
            "student_metrics": student_metrics,
            "Q_terms": {
                "A": student_metrics.get("A"),
                "G": student_metrics.get("G"),
                "F": compute_structural_fidelity(existing_cot, fixed_cot, spans[chosen_idx].text, changed_region, op),
                "C": compute_edit_cost(spans[chosen_idx].text, changed_region, op),
                "Q": best_Q,
            },
        }
    else:
        fixed_cot = existing_cot
        changed = False
        reason = "no_valid_gapaware_candidate_keep_original"
        chosen_idx = int(targets[0]["idx"]) if targets else -1
        chosen_type = "keep"
        changed_region = ""
        best_Q = 0.0
        chosen_meta = {}

    if 0 <= chosen_idx < len(spans):
        local_before = get_local_window(existing_cot, spans, chosen_idx, radius=1)
        if changed and changed_region.strip() and changed_region.strip() in fixed_cot:
            pos = fixed_cot.find(changed_region.strip())
            left = max(0, pos - 900)
            right = min(len(fixed_cot), pos + len(changed_region.strip()) + 900)
            local_after = fixed_cot[left:right].strip()
        else:
            local_after = local_before
        target_text = spans[chosen_idx].text
    else:
        local_before = ""
        local_after = ""
        target_text = ""

    fixed_spans = split_spans(fixed_cot, max_spans=max(18, split_max_steps * 3))
    dbg = {
        "version": VERSION,
        "method_formula": {
            "target_R": "R_i = 0.40 * O_i + 0.40 * D_i + 0.20 * S_i",
            "candidate_Q": "Q = 0.35 * A + 0.35 * G + 0.20 * F - 0.10 * C",
        },
        "requested_fix_model": model,
        "actual_fix_model": actual_model_used,
        "changed": bool(changed),
        "fallback": not bool(changed),
        "reason": reason,
        "chosen_target_idx": chosen_idx,
        "chosen_target_1based": chosen_idx + 1 if chosen_idx >= 0 else None,
        "chosen_target_text": target_text,
        "chosen_candidate_type": chosen_type,
        "chosen_candidate_steps": [changed_region.strip()] if changed_region.strip() else [],
        "chosen_score": best_Q,
        "chosen_meta": chosen_meta,
        "changed_region": changed_region,
        "local_before": local_before,
        "local_after": local_after,
        "base_n_steps": len(spans),
        "final_n_steps": len(fixed_spans),
        "base_words": word_count(existing_cot),
        "final_words": word_count(fixed_cot),
        "proxy_answer": proxy_answer,
        "top_targets": [
            {
                "idx": int(t["idx"]),
                "one_based": int(t["idx"]) + 1,
                "R": float(t.get("R", 0.0)),
                "R_adj": float(t.get("R_adj", 0.0)),
                "O": float(t.get("O", 0.0)),
                "D": float(t.get("D", 0.0)),
                "S": float(t.get("S", 0.0)),
                "text_preview": t.get("text", "")[:300],
            }
            for t in targets
        ],
        "all_step_scores": [
            {
                "idx": int(x["idx"]),
                "one_based": int(x["idx"]) + 1,
                "R": float(x.get("R", 0.0)),
                "R_adj": float(x.get("R_adj", 0.0)),
                "O": float(x.get("O", 0.0)),
                "D": float(x.get("D", 0.0)),
                "S": float(x.get("S", 0.0)),
                "penalty": float(x.get("penalty", 0.0)),
                "text_preview": x.get("text", "")[:180],
            }
            for x in all_step_scores
        ],
        "teacher_candidate_count": len(candidates),
        "main_valid_count": len(valid),
        "backup_valid_count": len(backup_valid),
        "candidate_eval_infos": eval_infos,
    }
    return build_train_record(item, fixed_cot, dbg)


# -----------------------------
# CLI
# -----------------------------
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_jsonl", type=str, default="/data/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_final.jsonl")
    parser.add_argument("--output_jsonl", type=str, default="/data/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_v10_gapaware_controller.jsonl")
    parser.add_argument("--max_samples", type=int, default=-1)

    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--fallback_model", type=str, default="")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_tokens", type=int, default=1400)
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--flush_every", type=int, default=10)

    parser.add_argument("--student_model_path", type=str, required=True)
    parser.add_argument("--student_device", type=str, default="cuda")
    parser.add_argument("--student_dtype", type=str, default="float16")
    parser.add_argument("--student_max_source_len", type=int, default=1024)
    parser.add_argument("--student_max_target_len", type=int, default=128)
    parser.add_argument("--cons_samples", type=int, default=0)

    parser.add_argument("--target_topk", type=int, default=3)
    parser.add_argument("--split_max_steps", type=int, default=12)
    parser.add_argument("--max_total_steps", type=int, default=18, help="Kept for CLI compatibility; no full-solution truncation is performed.")
    parser.add_argument("--answer_loss_tolerance", type=float, default=0.12)
    parser.add_argument("--local_loss_tolerance", type=float, default=0.12)
    parser.add_argument("--min_q", type=float, default=0.18)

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
    print(f"answer_loss_tolerance={args.answer_loss_tolerance}, local_loss_tolerance={args.local_loss_tolerance}, min_q={args.min_q}")
    print("target formula: R_i = 0.40*O_i + 0.40*D_i + 0.20*S_i")
    print("candidate formula: Q = 0.35*A + 0.35*G + 0.20*F - 0.10*C")

    buffer: List[Dict[str, Any]] = []
    changed_counter = 0
    cand_counter: Counter = Counter()
    reason_counter: Counter = Counter()
    base_steps_sum = 0
    max_base_steps = 0

    def flush():
        nonlocal buffer
        if buffer:
            append_jsonl(args.output_jsonl, buffer)
            buffer = []

    max_workers = max(1, int(args.num_workers))
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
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
                args.answer_loss_tolerance,
                args.local_loss_tolerance,
                args.min_q,
            ): item
            for item in pending
        }
        pbar = tqdm(total=len(pending), desc="Local step fix v10 gapaware-controller-v2")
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
                bs = int(dbg.get("base_n_steps", 0) or 0)
                base_steps_sum += bs
                max_base_steps = max(max_base_steps, bs)
                buffer.append(out)
                if len(buffer) >= args.flush_every:
                    flush()
                pbar.set_postfix({
                    "changed": changed_counter,
                    "type": str(dbg.get("chosen_candidate_type", "keep")),
                    "steps": f"{dbg.get('base_n_steps', '?')}->{dbg.get('final_n_steps', '?')}",
                })
            except Exception as e:
                print(f"[ERROR] sample_id={sid} failed: {repr(e)}")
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
    print(f"avg_base_steps={avg_base_steps:.2f}")
    print(f"max_base_steps={max_base_steps}")
    print(f"Done. Saved to: {args.output_jsonl}")
    print("=" * 100)


if __name__ == "__main__":
    main()
