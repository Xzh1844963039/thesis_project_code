#gap_repro/fix_existing_cot_local_step_v9_student_editor_verifier_v2_candidate_pool.py
# -*- coding: utf-8 -*-
"""
fix_existing_cot_local_step_v9_student_editor_verifier_v2_candidate_pool.py

V9 student-aware local CoT editor.

Core loop:
1) Student detector: use student-side step metrics to locate hard-to-learn local chunks.
2) Teacher editor: ask a stronger teacher to make a small local pedagogical edit.
3) Student verifier: accept only if the edited CoT does not hurt answer prediction and improves
   local learnability signals, or is neutral on student metrics but clearly safe.
4) Safe gate: only checks formatting/final-answer/future-leakage/repetition basics.

This version intentionally avoids the previous dead-rule failure where rule gates accepted either
low-value bridges or nothing at all. The student model participates both before and after editing.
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
VERSION = "v9_student_editor_verifier_v2_candidate_pool"

STUDENT = None
STUDENT_LOCK = threading.Lock()

ALLOWED_TYPES = {"rewrite_target", "insert_after", "step_split", "bridge_insert"}

FINAL_CUES = [
    "final answer", "the answer is", "thus the answer", "therefore the answer",
    "hence the answer", "boxed", "\\boxed",
]

SETUP_CUES = [
    "we are given", "given the", "define variables", "identify", "understanding",
    "configuration", "the following data", "we will follow", "list the",
]

GENERIC_ONLY_CUES = [
    "now we", "next we", "we can now", "we will", "this means we need",
    "this leads us", "the theorem applies", "standard form",
]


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


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text or ""))


def count_math_anchors(text: str) -> int:
    if not text:
        return 0
    score = 0
    score += len(re.findall(r"\\[A-Za-z]+", text))
    score += len(re.findall(r"-?\d+(?:\.\d+)?", text))
    score += text.count("=")
    score += text.count("\\implies")
    score += text.count("\\equiv")
    return score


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
    if abs(t.count("{") - t.count("}")) >= 2:
        return True
    return False


@dataclass
class Span:
    idx: int
    start: int
    end: int
    text: str


# -----------------------------
# Span split preserving offsets
# -----------------------------
def _is_step_header_line(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    if re.match(r"^#{1,4}\s*(?:Step\s*)?\d+\b", s, flags=re.I):
        return True
    if re.match(r"^#{1,4}\s*Step\s*\d+\s*[:.\-]", s, flags=re.I):
        return True
    if re.match(r"^\d+\s*[\.)]\s*\*\*[^*]{2,100}\*\*\s*:?", s):
        return True
    if re.match(r"^\d+\s*[\.)]\s*(?:Step\s*)?[A-Z][^\n]{2,100}:\s*$", s):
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
# Student detector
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


def is_setup_span(text: str, idx: int, n: int) -> bool:
    low = plain_for_sim(text)
    wc = word_count(text)
    anchors = count_math_anchors(text)
    if idx <= 1 and any(c in low for c in ["we are given", "given", "define", "let", "identify", "configuration", "we will follow"]):
        return True
    if idx <= 1 and wc >= 45 and anchors <= 8:
        return True
    if any(c in low for c in ["list the prices", "identify the geometry", "define variables", "understanding the"]):
        return True
    return False


def has_real_derivation_signal(text: str) -> bool:
    low = (text or "").lower()
    anchors = count_math_anchors(text)
    return (
        anchors >= 3 or "=" in text or "\\implies" in text or "\\equiv" in text or
        any(x in low for x in ["substitute", "rearrang", "simplif", "therefore", "thus", "hence", "so", "solve", "derive"])
    )


def heuristic_target_score(text: str, idx: int, n: int) -> float:
    words = word_count(text)
    anchors = count_math_anchors(text)
    low = (text or "").lower()
    score = min(words / 45.0, 2.0)
    if anchors >= 3:
        score += 0.8
    if "=" in text:
        score += 0.45
    if any(x in low for x in ["therefore", "thus", "hence", "so", "it follows", "rearrang", "substitut", "simplif"]):
        score += 0.45
    if any(x in low for x in ["obviously", "clearly", "directly", "immediately"]):
        score += 0.8
    score += 0.30 * (idx / max(1, n - 1))
    if idx <= 1:
        score -= 1.0
    if idx >= n - 2:
        score -= 1.2
    if is_final_span(text):
        score -= 4.0
    if is_setup_span(text, idx, n):
        score -= 2.0
    if not has_real_derivation_signal(text):
        score -= 1.0
    return score


def choose_targets(
    student: StudentScorer,
    question: str,
    spans: List[Span],
    gold_answer: str,
    topk: int,
    cons_samples: int = 0,
) -> List[Dict[str, Any]]:
    texts = span_texts(spans)
    n = len(texts)
    if not texts:
        return []
    try:
        with STUDENT_LOCK:
            infos = analyze_steps_with_student(student, question, texts, gold_answer, cons_samples=cons_samples)
    except Exception:
        infos = []

    targets = []
    for i, s in enumerate(texts):
        if i >= n - 1 or is_final_span(s) or is_setup_span(s, i, n) or not has_real_derivation_signal(s):
            continue
        info = infos[i] if i < len(infos) else {}
        heur = heuristic_target_score(s, i, n)
        # Student difficulty/learnability signals. delta_ans_ppl can be negative, but a large negative
        # may mean this step currently confuses the answer predictor, so use abs as a weak signal.
        delta = float(info.get("delta_ans_ppl", 0.0) or 0.0)
        ent = float(info.get("step_entropy", 0.0) or 0.0)
        jump = float(info.get("jump_score", 0.0) or 0.0)
        margin = float(info.get("step_margin", 0.0) or 0.0)
        tok_len = int(info.get("token_len", word_count(s)) or word_count(s))
        hybrid = 0.62 * heur + 0.25 * max(0.0, delta) + 0.12 * abs(delta) + 0.18 * ent + 0.28 * jump - 0.12 * margin + 0.04 * math.log(max(1, tok_len))
        targets.append({"idx": i, "score": float(hybrid), "heur": float(heur), "step_info": info, "text": s})
    targets.sort(key=lambda x: x["score"], reverse=True)
    return targets[:max(1, topk)]


def build_feedback(target: Dict[str, Any]) -> str:
    info = target.get("step_info", {}) or {}
    return (
        f'- step_ppl={float(info.get("step_ppl", 1.0) or 1.0):.4f}\n'
        f'- step_entropy={float(info.get("step_entropy", 0.0) or 0.0):.4f}\n'
        f'- step_margin={float(info.get("step_margin", 0.0) or 0.0):.4f}\n'
        f'- delta_ans_ppl={float(info.get("delta_ans_ppl", 0.0) or 0.0):.4f}\n'
        f'- jump_score={float(info.get("jump_score", 0.0) or 0.0):.4f}\n'
        'These are student-model difficulty signals. Edit only if the target likely creates a learning obstacle.'
    )


# -----------------------------
# Teacher editor
# -----------------------------
def build_prompt(question: str, spans: List[Span], target_idx: int, feedback: str) -> str:
    target_text = spans[target_idx].text
    prev_text = "\n\n".join([f"[Chunk {i+1}]\n{spans[i].text}" for i in range(max(0, target_idx-2), target_idx)]) or "(empty)"
    next_text = "\n\n".join([f"[Chunk {i+1}]\n{spans[i].text}" for i in range(target_idx+1, min(len(spans), target_idx+3))]) or "(empty)"
    local_context = "\n\n".join([f"[Chunk {i+1}]\n{spans[i].text}" for i in range(max(0, target_idx-3), min(len(spans), target_idx+4))])

    return f"""
You are editing teacher-generated math reasoning for a smaller student model.

The student model has selected the target chunk as hard to learn. Your job is to propose several LOCAL teaching-oriented fixes for this target. Do not rewrite the full solution.

Problem:
{question}

Local solution context:
{local_context}

Target chunk selected by the student model:
[Chunk {target_idx + 1}]
{target_text}

Previous context:
{prev_text}

Next context:
{next_text}

Student difficulty signals:
{feedback}

Output JSON only, with a candidate pool. Generate 2 to 4 candidates if any useful local fix is possible. The candidates should be diverse, not paraphrases of each other.

Allowed candidate types:
1. rewrite_target
   - Preferred type.
   - Replace the target chunk with a clearer version of the SAME reasoning.
   - Preserve the original heading/numbering if the target has one.
   - Make hidden algebra/logical operations explicit.
   - Do not remove formulas, variables, numbers, or final answer information.
2. insert_after
   - Insert ONE short bridge after the target chunk.
   - Use only when the target is okay but the transition into the next chunk has a missing middle relation.
   - The bridge must be derivable from previous context + target only.
   - It must not preview a result that is first derived in the next chunk or later.

Candidate quality requirements:
- Each candidate must fix a specific learning obstacle in the target.
- Prefer concrete mathematical transformations over prose.
- A good candidate may be slightly longer than the original if it exposes a hidden step.
- Do not add generic sentences such as "This means...", "Thus, we can see...", "Now we compute...", "The theorem applies..." unless followed by a concrete equation/operation.
- Do not merely repeat the target or the next chunk.
- Do not summarize given data.
- Do not change the final answer or unrelated chunks.
- Use LaTeX consistently; prefer \\sqrt{{x}} rather than unicode √.

Return this JSON schema:
{{
  "candidates": [
    {{
      "type": "rewrite_target" | "insert_after",
      "original_issue": "the specific hidden operation / jump / ambiguity in the target",
      "text": "full replacement target text for rewrite_target, or one bridge sentence/equation for insert_after",
      "why_better": "why this is easier for the student model to learn",
      "risk_check": {{
        "uses_future_information": false,
        "repeats_target_or_next": false,
        "changes_final_answer": false
      }}
    }}
  ]
}}

If there is truly no useful local edit, return {{"candidates": []}}.
No markdown fences. Valid JSON only.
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


def _normalize_teacher_candidate(c: Dict[str, Any], raw: str = "") -> Optional[Dict[str, Any]]:
    typ = str(c.get("type", c.get("decision", ""))).strip()
    if typ in {"step_split", "bridge_insert"}:
        typ = "rewrite_target" if typ == "step_split" else "insert_after"
    if typ not in {"rewrite_target", "insert_after"}:
        return None
    text = c.get("text", None)
    if text is None:
        text = c.get("revised_text", "") if typ == "rewrite_target" else c.get("insert_text", "")
    if isinstance(text, list):
        text = "\n".join([str(x).strip() for x in text if str(x).strip()])
    text = normalize_text(str(text or ""))
    if not text:
        return None
    return {
        "decision": typ,
        "original_issue": normalize_text(str(c.get("original_issue", ""))),
        "revised_text": text if typ == "rewrite_target" else "",
        "insert_text": text if typ == "insert_after" else "",
        "why_better": normalize_text(str(c.get("why_better", ""))),
        "risk_check": c.get("risk_check", {}) if isinstance(c.get("risk_check", {}), dict) else {},
        "raw": raw[:1200],
    }


def parse_teacher_edits(raw: str, max_candidates: int = 4) -> List[Dict[str, Any]]:
    try:
        obj = json.loads(_extract_json_object(raw))
    except Exception:
        return [{"decision": "keep", "parse_error": True, "raw": raw[:500]}]

    cands = obj.get("candidates", None)
    out: List[Dict[str, Any]] = []
    if isinstance(cands, list):
        for c in cands:
            if isinstance(c, dict):
                norm = _normalize_teacher_candidate(c, raw=raw)
                if norm is not None:
                    out.append(norm)
    else:
        decision = str(obj.get("decision", "keep")).strip()
        if decision in {"rewrite_target", "insert_after", "step_split", "bridge_insert"}:
            norm = _normalize_teacher_candidate(obj, raw=raw)
            if norm is not None:
                out.append(norm)

    dedup: List[Dict[str, Any]] = []
    for c in out:
        txt = c.get("revised_text") or c.get("insert_text") or ""
        if any(text_sim(txt, (d.get("revised_text") or d.get("insert_text") or "")) > 0.88 for d in dedup):
            continue
        dedup.append(c)
        if len(dedup) >= max_candidates:
            break
    return dedup if dedup else [{"decision": "keep", "raw": raw[:500]}]


def parse_teacher_edit(raw: str) -> Dict[str, Any]:
    edits = parse_teacher_edits(raw, max_candidates=1)
    return edits[0] if edits else {"decision": "keep", "raw": raw[:500]}


# -----------------------------
# Apply edits and safe gates
# -----------------------------
def extract_step_heading_and_body(seg: str) -> Tuple[str, str]:
    s = seg or ""
    m = re.match(r"^(\s*\d+\s*[\.)]\s*\*\*[^\n*]{2,100}\*\*:?\s*\n)", s)
    if m:
        return m.group(1), s[m.end():]
    m = re.match(r"^(\s*#{1,4}\s*(?:Step\s*)?\d+[^\n]*\n)", s, flags=re.I)
    if m:
        return m.group(1), s[m.end():]
    return "", s


def preserve_heading_if_needed(original_segment: str, revised: str) -> str:
    heading, _body = extract_step_heading_and_body(original_segment)
    if not heading:
        return revised.strip()
    if revised.strip().startswith(heading.strip()):
        return revised.strip()
    # If teacher returned only body, put original heading back.
    if not _is_step_header_line(revised.splitlines()[0] if revised.splitlines() else ""):
        return heading.rstrip() + "\n" + revised.strip()
    return revised.strip()


def apply_edit(original: str, spans: List[Span], target_idx: int, edit: Dict[str, Any]) -> Tuple[str, str, str]:
    span = spans[target_idx]
    orig_seg = original[span.start:span.end]
    decision = edit.get("decision", "keep")

    if decision == "rewrite_target":
        revised = preserve_heading_if_needed(orig_seg.strip("\n"), edit.get("revised_text", ""))
        leading = re.match(r"^\s*", orig_seg).group(0)
        trailing = re.search(r"\s*$", orig_seg).group(0)
        changed_region = leading + revised.strip() + trailing
        fixed = original[:span.start] + changed_region + original[span.end:]
        return fixed, changed_region, "rewrite_target"

    if decision == "insert_after":
        ins = edit.get("insert_text", "").strip()
        changed_region = "\n\n" + ins + "\n"
        fixed = original[:span.end] + changed_region + original[span.end:]
        return fixed, changed_region, "insert_after"

    return original, "", "keep"


def content_words(text: str) -> List[str]:
    toks = re.findall(r"[a-zA-Z0-9]+", plain_for_sim(text))
    stop = {"the","a","an","we","can","to","of","and","or","in","for","this","that","is","are","be","as","by","from","then","now","it","with"}
    return [t for t in toks if t not in stop and len(t) > 1]


def content_overlap_ratio(a: str, b: str) -> float:
    aa, bb = set(content_words(a)), set(content_words(b))
    if not aa or not bb:
        return 0.0
    return len(aa & bb) / max(1, min(len(aa), len(bb)))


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
        if 6 <= len(u) <= 240:
            out.append(u)
    return out


def units_appear_in_text(cand_text: str, text: str) -> bool:
    cp = plain_for_sim(cand_text)
    tp = plain_for_sim(text)
    if len(cp) >= 22 and cp in tp:
        return True
    for u in extract_equationish_units(cand_text):
        up = plain_for_sim(u)
        if len(up) >= 12 and up in tp:
            return True
    return False


def looks_generic_only(text: str) -> bool:
    low = plain_for_sim(text)
    if word_count(text) < 5:
        return True
    if any(c in low for c in GENERIC_ONLY_CUES) and count_math_anchors(text) < 3:
        return True
    # A pure planning sentence is low-value; a concrete algebraic sentence can pass.
    if re.match(r"^(now|next|then)\b", low) and "=" not in text:
        return True
    return False


def safe_gate(original: str, spans: List[Span], target_idx: int, edit: Dict[str, Any], fixed: str, changed_region: str) -> Tuple[bool, str, Dict[str, Any]]:
    decision = edit.get("decision", "keep")
    target = spans[target_idx].text
    next_text = spans[target_idx + 1].text if target_idx + 1 < len(spans) else ""
    suffix = original[spans[target_idx].end:]
    changed = changed_region.strip()
    risk = edit.get("risk_check", {}) or {}
    meta = {
        "decision": decision,
        "changed_words": word_count(changed),
        "target_words": word_count(target),
        "changed_anchors": count_math_anchors(changed),
        "target_anchors": count_math_anchors(target),
        "teacher_issue": edit.get("original_issue", ""),
        "teacher_why": edit.get("why_better", ""),
        "teacher_risk": risk,
    }

    if decision == "keep":
        return False, "teacher_keep", meta
    if not changed or fixed == original:
        return False, "no_actual_change", meta
    if is_final_span(target):
        return False, "target_is_final", meta
    if is_setup_span(target, target_idx, len(spans)) and decision == "insert_after":
        return False, "insert_after_setup_span", meta
    if has_corrupted_latex(changed):
        return False, "corrupted_latex", meta
    if has_boxed(original) and not has_boxed(fixed):
        return False, "lost_boxed", meta
    if extract_last_boxed(original) and extract_last_boxed(fixed) and extract_last_boxed(original) != extract_last_boxed(fixed):
        return False, "boxed_answer_changed", meta
    if len(fixed) > max(int(len(original) * 1.18), len(original) + 420):
        return False, "fixed_too_long", meta
    if risk.get("uses_future_information") is True or risk.get("changes_final_answer") is True:
        return False, "teacher_risk_check_failed", meta
    if looks_generic_only(changed):
        return False, "generic_only_change", meta

    # Repetition/future leakage gate is now a safety net, not the main quality judge.
    if decision == "insert_after":
        if text_sim(changed, target) >= 0.82 or (units_appear_in_text(changed, target) and content_overlap_ratio(changed, target) >= 0.75):
            return False, "insert_repeats_target", meta
        if text_sim(changed, next_text) >= 0.78 or units_appear_in_text(changed, next_text):
            return False, "insert_repeats_next", meta
        cp = plain_for_sim(changed)
        sp = plain_for_sim(suffix)
        pp = plain_for_sim(original[:spans[target_idx].end])
        if len(cp) >= 30 and cp in sp and cp not in pp:
            return False, "insert_future_leak_exact", meta
    elif decision == "rewrite_target":
        tw, cw = word_count(target), word_count(changed)
        if tw >= 35 and cw < max(16, int(0.45 * tw)):
            return False, "rewrite_too_short_destructive", meta
        if count_math_anchors(target) >= 6 and count_math_anchors(changed) < max(2, int(0.45 * count_math_anchors(target))):
            return False, "rewrite_loses_math_anchors", meta
        if text_sim(changed, target) >= 0.96:
            return False, "rewrite_no_meaningful_change", meta

    return True, "safe_ok", meta


# -----------------------------
# Student verifier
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


def verify_with_student(
    student: StudentScorer,
    question: str,
    proxy_answer: str,
    original: str,
    fixed: str,
    spans: List[Span],
    target_idx: int,
    edit_type: str,
    changed_region: str,
    max_source_len: int,
    max_target_len: int,
    answer_loss_tolerance: float = 0.10,
    local_loss_tolerance: float = 0.08,
) -> Tuple[bool, str, Dict[str, Any]]:
    # Full answer likelihood: the edited reasoning should not make the gold/proxy answer harder.
    base_ans = score_answer_loss(student, question, original, proxy_answer)
    fixed_ans = score_answer_loss(student, question, fixed, proxy_answer)
    base_loss = float(base_ans.get("loss", 0.0))
    fixed_loss = float(fixed_ans.get("loss", 0.0))
    ans_delta_loss = base_loss - fixed_loss  # positive is improvement

    texts = span_texts(spans)
    prev_old = texts[:target_idx]
    target_old = spans[target_idx].text
    old_step = score_step_loss(student, question, prev_old, target_old, max_source_len, max_target_len)

    local_delta = 0.0
    local_kind = "target_step"
    extra: Dict[str, Any] = {}

    if edit_type == "rewrite_target":
        new_spans = split_spans(fixed, max_spans=max(40, len(spans) + 8))
        # Reuse same index if possible; otherwise use changed region.
        new_target = new_spans[target_idx].text if target_idx < len(new_spans) else changed_region
        new_step = score_step_loss(student, question, prev_old, new_target, max_source_len, max_target_len)
        local_delta = float(old_step.get("step_loss", 0.0)) - float(new_step.get("step_loss", 0.0))
        extra["new_step_loss"] = float(new_step.get("step_loss", 0.0))
        extra["new_step_ppl"] = float(new_step.get("step_ppl", 1.0))

    elif edit_type == "insert_after":
        # For insertion, check whether the inserted bridge helps the student predict the next original chunk.
        if target_idx + 1 < len(texts):
            next_step = texts[target_idx + 1]
            before_next = score_step_loss(student, question, texts[:target_idx+1], next_step, max_source_len, max_target_len)
            inserted = changed_region.strip()
            after_next = score_step_loss(student, question, texts[:target_idx+1] + [inserted], next_step, max_source_len, max_target_len)
            local_delta = float(before_next.get("step_loss", 0.0)) - float(after_next.get("step_loss", 0.0))
            local_kind = "next_step_after_insert"
            extra["before_next_loss"] = float(before_next.get("step_loss", 0.0))
            extra["after_next_loss"] = float(after_next.get("step_loss", 0.0))
        else:
            # No next step; use inserted step predictability as a fallback.
            inserted_score = score_step_loss(student, question, texts[:target_idx+1], changed_region.strip(), max_source_len, max_target_len)
            local_delta = 0.0
            extra["inserted_step_loss"] = float(inserted_score.get("step_loss", 0.0))

    answer_safe = fixed_loss <= base_loss + answer_loss_tolerance
    answer_better = ans_delta_loss >= 0.015
    local_better = local_delta >= 0.015
    local_safe = local_delta >= -local_loss_tolerance

    # Candidate-pool version: the student verifier is used to rank many alternatives.
    # Require answer safety and local safety. Strong local improvement is preferred in scoring,
    # but locally-neutral rewrite candidates are allowed because student loss is noisy.
    ok = bool(answer_safe and local_safe and (local_better or answer_better or edit_type == "rewrite_target"))
    reason = "student_verified" if ok else "student_verifier_reject"

    meta = {
        "base_answer_loss": base_loss,
        "fixed_answer_loss": fixed_loss,
        "ans_delta_loss": ans_delta_loss,
        "base_answer_ppl": float(base_ans.get("ppl", 1.0)),
        "fixed_answer_ppl": float(fixed_ans.get("ppl", 1.0)),
        "old_step_loss": float(old_step.get("step_loss", 0.0)),
        "old_step_ppl": float(old_step.get("step_ppl", 1.0)),
        "local_delta_loss": local_delta,
        "local_kind": local_kind,
        "answer_safe": answer_safe,
        "answer_better": answer_better,
        "local_better": local_better,
        "local_safe": local_safe,
        **extra,
    }
    return ok, reason, meta


def composite_score(safe_meta: Dict[str, Any], verifier_meta: Dict[str, Any], target_score: float) -> float:
    ans_gain = float(verifier_meta.get("ans_delta_loss", 0.0))
    local_gain = float(verifier_meta.get("local_delta_loss", 0.0))
    changed_words = float(safe_meta.get("changed_words", 0.0))
    decision = str(safe_meta.get("decision", ""))
    rewrite_bonus = 0.08 if decision == "rewrite_target" else 0.0
    return float(1.35 * local_gain + 0.45 * ans_gain + 0.08 * target_score + rewrite_bonus - 0.0015 * max(0.0, changed_words - 70.0))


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
) -> Dict[str, Any]:
    q = str(item.get("question", "")).strip()
    existing_cot = extract_existing_cot(item)
    if not q or not existing_cot:
        raise ValueError("missing question or existing cot")

    spans = split_spans(existing_cot, max_spans=max(12, split_max_steps * 3))
    if len(spans) < 3:
        dbg = {
            "version": VERSION,
            "changed": False,
            "fallback": True,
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
    targets = choose_targets(student, q, spans, proxy_answer, topk=target_topk, cons_samples=cons_samples)

    eval_infos: List[Dict[str, Any]] = []
    valid: List[Tuple[float, Dict[str, Any], int, Dict[str, Any], Dict[str, Any], str, str, str]] = []
    actual_model_used = model

    for target in targets:
        tidx = int(target["idx"])
        prompt = build_prompt(q, spans, tidx, build_feedback(target))
        raw, actual_model_used = teacher_generate(prompt, model, fallback_model, temperature, top_p, max_tokens)
        edits = parse_teacher_edits(raw, max_candidates=4)

        for cand_id, edit in enumerate(edits):
            info_base = {
                "target_idx": tidx,
                "target_1based": tidx + 1,
                "candidate_id": cand_id,
                "target_score": float(target.get("score", 0.0)),
                "target_text_preview": spans[tidx].text[:240],
                "teacher_decision": edit.get("decision"),
                "teacher_issue": edit.get("original_issue", ""),
                "teacher_why": edit.get("why_better", ""),
                "raw_preview": raw[:500],
            }

            fixed, changed_region, edit_type = apply_edit(existing_cot, spans, tidx, edit)
            safe_ok, safe_reason, safe_meta = safe_gate(existing_cot, spans, tidx, edit, fixed, changed_region)
            info_base.update({"safe_ok": safe_ok, "safe_reason": safe_reason, **safe_meta})

            if not safe_ok:
                eval_infos.append(info_base)
                continue

            verify_ok, verify_reason, verify_meta = verify_with_student(
                student,
                q,
                proxy_answer,
                existing_cot,
                fixed,
                spans,
                tidx,
                edit_type,
                changed_region,
                student_max_source_len,
                student_max_target_len,
                answer_loss_tolerance=answer_loss_tolerance,
                local_loss_tolerance=local_loss_tolerance,
            )
            score = composite_score(safe_meta, verify_meta, float(target.get("score", 0.0)))
            info_base.update({"verify_ok": verify_ok, "verify_reason": verify_reason, "score": score, **verify_meta})
            eval_infos.append(info_base)

            if verify_ok:
                valid.append((score, edit, tidx, safe_meta, verify_meta, fixed, changed_region, edit_type))

    if valid:
        valid.sort(key=lambda x: x[0], reverse=True)
        best_score, best_edit, chosen_idx, safe_meta, verifier_meta, fixed_cot, changed_region, edit_type = valid[0]
        changed = True
        reason = "student_verified_teacher_edit"
        chosen_type = edit_type
        chosen_steps = [changed_region.strip()]
        chosen_meta = {"safe": safe_meta, "verifier": verifier_meta, "teacher": best_edit}
    else:
        fixed_cot = existing_cot
        changed = False
        reason = "no_student_verified_edit_keep_original"
        chosen_type = "keep"
        chosen_steps = []
        chosen_idx = int(targets[0]["idx"]) if targets else -1
        best_score = 0.0
        chosen_meta = {}
        changed_region = ""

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

    fixed_spans = split_spans(fixed_cot, max_spans=max(12, split_max_steps * 3))
    dbg = {
        "version": VERSION,
        "requested_fix_model": model,
        "actual_fix_model": actual_model_used,
        "changed": bool(changed),
        "fallback": not bool(changed),
        "reason": reason,
        "chosen_target_idx": chosen_idx,
        "chosen_target_1based": chosen_idx + 1 if chosen_idx >= 0 else None,
        "chosen_target_text": target_text,
        "chosen_candidate_type": chosen_type,
        "chosen_candidate_steps": chosen_steps,
        "chosen_score": best_score,
        "chosen_meta": chosen_meta,
        "changed_region": changed_region,
        "local_before": local_before,
        "local_after": local_after,
        "base_n_steps": len(spans),
        "final_n_steps": len(fixed_spans),
        "base_words": word_count(existing_cot),
        "final_words": word_count(fixed_cot),
        "proxy_answer": proxy_answer,
        "candidate_eval_infos": eval_infos,
    }
    return build_train_record(item, fixed_cot, dbg)


# -----------------------------
# CLI
# -----------------------------
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_jsonl", type=str, default="/data/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_final.jsonl")
    parser.add_argument("--output_jsonl", type=str, default="/data/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_v9_student_editor_verifier.jsonl")
    parser.add_argument("--max_samples", type=int, default=-1)

    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--fallback_model", type=str, default="")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_tokens", type=int, default=720)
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
    parser.add_argument("--answer_loss_tolerance", type=float, default=0.10)
    parser.add_argument("--local_loss_tolerance", type=float, default=0.08)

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
    print(f"answer_loss_tolerance={args.answer_loss_tolerance}, local_loss_tolerance={args.local_loss_tolerance}")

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
            ): item
            for item in pending
        }
        pbar = tqdm(total=len(pending), desc="Local step fix v9 student-editor-verifier-v2-pool")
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
