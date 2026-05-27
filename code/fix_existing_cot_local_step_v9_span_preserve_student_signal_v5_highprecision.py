#gap_repro/fix_existing_cot_local_step_v9_span_preserve_student_signal_v5_highprecision.py
# -*- coding: utf-8 -*-
"""
fix_existing_cot_local_step_v9_span_preserve_student_signal_v5_highprecision.py

V9 span-preserve local CoT fixer.

Design goals:
1. Preserve the original CoT formatting as much as possible.
   - Do NOT split then re-join the whole solution.
   - Only splice the accepted local replacement / insertion into the original string.
2. Use student-side signals to select likely difficult interior spans.
3. Ask the teacher to first diagnose whether there is a real local gap.
   - The teacher may return an empty candidate list.
   - The teacher is NOT forced to generate low-value edits.
4. Use strict code-side gates to reject:
   - future leakage: candidate repeats/uses relations that only appear later;
   - generic planning sentences;
   - repeated/summarized given data;
   - damaged LaTeX / markdown;
   - destructive replacement;
   - edits around final answer / setup-only spans.

Expected usage:
python fix_existing_cot_local_step_v9_span_preserve_student_signal_v5_highprecision.py \
  --input_jsonl /data/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_final.jsonl \
  --output_jsonl /data/xzh/gap_repro/data/srft_openr1_math_46k_fixed100_gpt4omini_cot_v9_span_preserve_student_signal_v5_highprecision.jsonl \
  --max_samples 100 \
  --model gpt-4o-mini \
  --fallback_model '' \
  --student_model_path /data/xzh/models/Qwen2.5-Math-1.5B \
  --student_device cuda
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
from src.step_metrics import analyze_steps_with_student


SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."

STUDENT = None
STUDENT_LOCK = threading.Lock()

ALLOWED_TYPES_DEFAULT = {"step_split", "bridge_insert"}

GENERIC_BAD_PATTERNS = [
    r"^now[, ]+we\s+",
    r"^next[, ]+we\s+",
    r"^we\s+can\s+now\s+",
    r"^this\s+gives\s+us\s+the\s+(equation|expression|standard\s+form)",
    r"^this\s+means\s+we\s+need\s+to\s+find",
    r"^this\s+leads\s+us\s+to\s+the\s+equation",
    r"^we\s+will\s+",
    r"^let'?s\s+",
    r"^recognize\s+that\s+",
    r"^identify\s+",
    r"^list\s+",
    r"^calculate\s+the\s+angle\s+",
    r"^calculate\s+the\s+total\s+",
    r"^then[, ]+find\s+",
    r"^the\s+ballot\s+theorem\s+applies",
    r"^since\s+.*\b(can|must)\s+express\b",
    r"^from\s+the\s+maximum\s+value\s+condition",
    r"^we\s+can\s+express\b",
    r"^this\s+simplifies\s+to\b",
    r"^the\s+total\s+area\s+of\s+the\s+smaller\s+triangles\s+is",
]

FUTURE_REF_PATTERNS = [
    r"\bequation\s+\d+\b",
    r"\bfrom\s+equation\s+\d+\b",
    r"\bsubstitut(?:e|ing)\b.*\bequation\s+\d+\b",
    r"\busing\s+the\s+previous(?:ly)?\s+found\b",
    r"\bas\s+shown\s+above\b",
]

SETUP_CUES = [
    "given", "we are given", "identify", "define", "let ", "denote", "problem states",
    "list", "understanding", "configuration", "the following data", "we will follow",
]

FINAL_CUES = [
    "final answer", "the answer is", "thus the answer", "therefore the answer",
    "hence the answer", "boxed", "\\boxed",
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
        pos = txt.find(marker)
        tail = txt[pos + len(marker):].strip()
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


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text or ""))


def plain_for_sim(text: str) -> str:
    t = (text or "").lower()
    t = t.replace("\\", "")
    t = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def text_sim(a: str, b: str) -> float:
    aa = plain_for_sim(a)
    bb = plain_for_sim(b)
    if not aa or not bb:
        return 0.0
    return SequenceMatcher(None, aa, bb).ratio()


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


@dataclass
class Span:
    idx: int
    start: int
    end: int
    text: str


# -----------------------------
# Span splitting with offsets
# -----------------------------
def _is_step_header_line(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    if re.match(r"^#{1,4}\s*(?:Step\s*)?\d+\b", s, flags=re.I):
        return True
    if re.match(r"^#{1,4}\s*Step\s*\d+\s*[:.\-]", s, flags=re.I):
        return True
    if re.match(r"^\d+\s*[\.)]\s*\*\*[^*]{2,80}\*\*\s*:?", s):
        return True
    if re.match(r"^\d+\s*[\.)]\s*(?:Step\s*)?[A-Z][^\n]{2,90}:\s*$", s):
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
    """Split solution into coarse editable spans while preserving original offsets."""
    original = text or ""
    if not original.strip():
        return []

    lines = _line_boundaries(original)
    header_starts = []
    for start, end, line in lines:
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
        # Paragraph split by blank lines, but keep display math blocks inside paragraphs.
        para_bounds = []
        starts = [0]
        for m in re.finditer(r"\n\s*\n", original):
            starts.append(m.end())
        starts = sorted(set(starts))
        for i, st in enumerate(starts):
            en = starts[i + 1] if i + 1 < len(starts) else len(original)
            if original[st:en].strip():
                para_bounds.append((st, en))

        # If too few/coarse, split on numbered lines / long paragraphs.
        if len(para_bounds) >= 3:
            spans = para_bounds
        else:
            # Sentence-ish fallback, preserving offsets.
            starts2 = [0]
            for m in re.finditer(r"(?<=[.!?。！？])\s+(?=[A-Z0-9\\])", original):
                starts2.append(m.end())
            starts2 = sorted(set(starts2))
            for i, st in enumerate(starts2):
                en = starts2[i + 1] if i + 1 < len(starts2) else len(original)
                if original[st:en].strip():
                    spans.append((st, en))

    # Merge very short spans into neighbors unless they are final/boxed.
    merged: List[Tuple[int, int]] = []
    for st, en in spans:
        seg = original[st:en]
        if merged and word_count(seg) < 12 and not has_boxed(seg):
            pst, _ = merged[-1]
            merged[-1] = (pst, en)
        else:
            merged.append((st, en))

    # If there are too many spans, merge adjacent spans to keep target selection stable.
    while len(merged) > max_spans:
        # merge the shortest non-final span with next if possible
        lengths = [(i, word_count(original[st:en])) for i, (st, en) in enumerate(merged)]
        lengths.sort(key=lambda x: x[1])
        did = False
        for i, _ in lengths:
            if i < len(merged) - 1:
                st, _en = merged[i]
                _st2, en2 = merged[i + 1]
                merged[i:i + 2] = [(st, en2)]
                did = True
                break
            elif i > 0:
                st0, _en0 = merged[i - 1]
                _st, en = merged[i]
                merged[i - 1:i + 1] = [(st0, en)]
                did = True
                break
        if not did:
            break

    out: List[Span] = []
    for i, (st, en) in enumerate(merged):
        txt = original[st:en].strip("\n")
        if txt.strip():
            # keep offsets on original boundaries; text only stripped for analysis/prompt
            out.append(Span(idx=len(out), start=st, end=en, text=txt))
    return out


def span_texts(spans: List[Span]) -> List[str]:
    return [s.text for s in spans]


def join_for_student(spans_or_texts: List[Any]) -> str:
    texts = []
    for x in spans_or_texts:
        if isinstance(x, Span):
            texts.append(x.text.strip())
        else:
            texts.append(str(x).strip())
    return "\n".join([x for x in texts if x]).strip()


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


def is_final_span(text: str) -> bool:
    low = (text or "").lower()
    if has_boxed(text):
        return True
    return any(cue in low for cue in FINAL_CUES)


def is_setup_span(text: str, idx: int, n: int) -> bool:
    low = plain_for_sim(text)
    wc = word_count(text)
    anchors = count_math_anchors(text)

    # Opening inventory/setup spans are usually bad targets for bridge insertion.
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
        anchors >= 3
        or "=" in text
        or "\\implies" in text
        or "\\equiv" in text
        or any(x in low for x in ["substitute", "rearrang", "simplif", "therefore", "thus", "hence", "so", "solve", "derive"])
    )


def v3_like_score(text: str, idx: int, n: int) -> float:
    words = word_count(text)
    anchors = count_math_anchors(text)
    low = (text or "").lower()

    score = 0.0
    score += min(words / 45.0, 2.2)
    if anchors >= 3:
        score += 0.9
    if "=" in text:
        score += 0.55
    if any(x in low for x in ["therefore", "thus", "hence", "so", "it follows", "rearrang", "substitut"]):
        score += 0.55
    if any(x in low for x in ["obviously", "clearly", "directly", "immediately"]):
        score += 0.9
    score += 0.45 * (idx / max(1, n - 1))

    if idx <= 1:
        score -= 1.25
    if idx >= n - 2:
        score -= 1.35
    if is_final_span(text):
        score -= 4.0
    if is_setup_span(text, idx, n):
        score -= 2.3
    if not has_real_derivation_signal(text):
        score -= 1.2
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
    except Exception as e:
        infos = []

    targets = []
    for i, s in enumerate(texts):
        if i >= n - 1:
            continue
        if is_final_span(s):
            continue
        if is_setup_span(s, i, n):
            continue
        if not has_real_derivation_signal(s):
            continue

        info = infos[i] if i < len(infos) else {}
        heur = v3_like_score(s, i, n)
        delta = max(0.0, float(info.get("delta_ans_ppl", 0.0) or 0.0))
        ent = float(info.get("step_entropy", 0.0) or 0.0)
        jump = float(info.get("jump_score", 0.0) or 0.0)
        tok_len = int(info.get("token_len", word_count(s)) or word_count(s))

        # Student signal is useful, but do not let it select setup spans.
        hybrid = 0.70 * heur + 0.65 * delta + 0.18 * ent + 0.25 * jump + 0.05 * math.log(max(1, tok_len))

        targets.append({
            "idx": i,
            "score": float(hybrid),
            "heur": float(heur),
            "step_info": info,
            "text": s,
        })

    targets.sort(key=lambda x: x["score"], reverse=True)
    return targets[: max(1, topk)]


def build_feedback(target: Dict[str, Any]) -> str:
    info = target.get("step_info", {}) or {}
    return (
        f'- step_entropy={float(info.get("step_entropy", 0.0) or 0.0):.4f}\n'
        f'- step_margin={float(info.get("step_margin", 0.0) or 0.0):.4f}\n'
        f'- delta_ans_ppl={float(info.get("delta_ans_ppl", 0.0) or 0.0):.4f}\n'
        f'- jump_score={float(info.get("jump_score", 0.0) or 0.0):.4f}\n'
        'Use these only as hints. Do not edit setup/inventory/final-answer chunks.'
    )


# -----------------------------
# Teacher prompt / parse
# -----------------------------
def build_prompt(question: str, spans: List[Span], target_idx: int, feedback: str) -> str:
    """High-precision prompt: generate edits only when they add a real local mathematical operation."""
    step_block = "\n\n".join([f"[Chunk {i+1}]\n{s.text}" for i, s in enumerate(spans)])
    if len(step_block) > 9000:
        left = max(0, target_idx - 4)
        right = min(len(spans), target_idx + 5)
        step_block = "\n\n".join([f"[Chunk {i+1}]\n{spans[i].text}" for i in range(left, right)])

    target_text = spans[target_idx].text
    prev_text = "\n\n".join([
        f"[Chunk {i+1}]\n{spans[i].text}"
        for i in range(max(0, target_idx - 2), target_idx)
    ]) or "(empty)"
    next_text = "\n\n".join([
        f"[Chunk {i+1}]\n{spans[i].text}"
        for i in range(target_idx + 1, min(len(spans), target_idx + 3))
    ]) or "(empty)"

    return f"""
You are a strict math-CoT editor for student-model SFT.

Goal: improve ONE local reasoning gap only if the edit is clearly better than the original target chunk.
Most targets should remain unchanged. Returning no candidates is good when the target is already clear.

Problem:
{question}

Existing solution chunks, for context only:
{step_block}

Target chunk:
[Chunk {target_idx + 1}]
{target_text}

Previous local context:
{prev_text}

Next local context:
{next_text}

Student-side difficulty signals:
{feedback}

Use a relative standard:
- GOOD edit: exposes a hidden algebraic/logical operation that the target currently compresses.
- NEUTRAL edit: restates, summarizes, or prettifies the target. Do NOT output it.
- BAD edit: uses a conclusion that appears later, repeats the next chunk, changes meaning, or harms formatting. Do NOT output it.

Allowed edit types:
1. step_split
   - Use only when the target chunk contains a dense derivation with multiple hidden operations.
   - Replace ONLY the reasoning body of the target with exactly two executable mathematical steps.
   - Do not remove or rewrite the original step heading.
   - Each step must contain a concrete transformation, not a planning sentence.

2. bridge_insert
   - Use rarely.
   - Insert exactly one bridge AFTER the target chunk.
   - The bridge must be derivable from previous context + target only.
   - The bridge must not repeat the target, the next chunk, or any later formula.
   - The bridge must contain a concrete operation such as subtracting, substituting, multiplying, expanding, combining like terms, or factoring.

Hard rejection rules:
- If the candidate is a paraphrase of something already in the target, return no candidates.
- If the candidate previews or repeats the next chunk, return no candidates.
- If the candidate only says "now/next/we can/this means/this leads/the theorem applies", return no candidates.
- If the target is setup, definitions, listing given values, or final answer, return no candidates.
- Do not add summary sentences such as "The total is ..." unless that exact intermediate total is missing and immediately used.
- Do not introduce new notation that is not locally defined.
- Preserve every equation, variable, number, and final answer.
- Use LaTeX consistently; do not use raw unicode √ when the original uses \sqrt.

Return valid JSON only:
{{
  "candidates": [
    {{
      "type": "step_split",
      "new_steps": ["executable mathematical step 1", "executable mathematical step 2"],
      "gap_type": "dense_derivation",
      "why": "specific hidden operation exposed"
    }},
    {{
      "type": "bridge_insert",
      "new_steps": ["one high-value bridge sentence/equation"],
      "gap_type": "missing_bridge",
      "why": "specific missing relation derived here"
    }}
  ]
}}

Good bridge example:
"From x - 4 = (x - 8)\\sqrt{{x}} + 2x - 16, subtract 2x - 16 from both sides to get 12 - x = (x - 8)\\sqrt{{x}}."

Bad bridge examples:
"Since BD + DC = BC, we can express BC as 31k."  // already in target
"The ballot theorem applies since A has fewer votes than B."  // generic
"This leads us to the equation ..."  // often future leakage or summary

If no candidate is clearly useful, return exactly:
{{"candidates": []}}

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
        time.sleep(0.9 * (k + 1))
    if last_err is not None:
        raise last_err
    return "", model


def _extract_json_object(raw: str) -> str:
    txt = (raw or "").strip()
    txt = re.sub(r"^```(?:json)?\s*", "", txt, flags=re.I).strip()
    txt = re.sub(r"\s*```$", "", txt).strip()
    m = re.search(r"\{[\s\S]*\}", txt)
    return m.group(0) if m else txt


def clean_candidate_step(s: str, max_words: int = 42) -> str:
    s = normalize_text(str(s))
    s = re.sub(r"^[-*]\s+", "", s).strip()
    s = re.sub(r"^Step\s*\d+\s*[:.)-]\s*", "", s, flags=re.I).strip()
    # Do not clip aggressively; clipping can break LaTeX. Reject too-long later.
    return s


def parse_candidates_json(raw: str, allow_local_correct: bool = False) -> List[Dict[str, Any]]:
    txt = _extract_json_object(raw)
    if not txt:
        return []
    try:
        obj = json.loads(txt)
    except Exception:
        return []

    cands_raw = obj.get("candidates", [])
    if not isinstance(cands_raw, list):
        # compatibility with older flat fields
        cands_raw = []
        for typ in ["step_split", "bridge_insert", "local_correct"]:
            if typ in obj:
                val = obj.get(typ)
                if typ == "step_split" and isinstance(val, str) and "||" in val:
                    steps = [x.strip() for x in val.split("||") if x.strip()]
                elif isinstance(val, list):
                    steps = val
                else:
                    steps = [val]
                cands_raw.append({"type": typ, "new_steps": steps, "gap_type": "legacy", "why": "legacy"})

    allowed = set(ALLOWED_TYPES_DEFAULT)
    if allow_local_correct:
        allowed.add("local_correct")

    out: List[Dict[str, Any]] = []
    for c in cands_raw:
        if not isinstance(c, dict):
            continue
        typ = str(c.get("type", "")).strip()
        if typ not in allowed:
            continue
        steps = c.get("new_steps", [])
        if isinstance(steps, str):
            if typ == "step_split" and "||" in steps:
                steps = [x.strip() for x in steps.split("||")]
            else:
                steps = [steps]
        if not isinstance(steps, list):
            continue
        cleaned = [clean_candidate_step(x) for x in steps]
        cleaned = [x for x in cleaned if x]
        if typ == "step_split" and len(cleaned) != 2:
            continue
        if typ == "bridge_insert" and len(cleaned) != 1:
            continue
        if typ == "local_correct" and len(cleaned) != 1:
            continue
        out.append({
            "type": typ,
            "new_steps": cleaned,
            "gap_type": str(c.get("gap_type", "")).strip(),
            "why": str(c.get("why", "")).strip(),
        })
    return out


# -----------------------------
# Candidate gates
# -----------------------------
def has_corrupted_latex(text: str) -> bool:
    t = text or ""
    # Common JSON/backslash damage symptoms seen in previous runs.
    if "\x0c" in t or "" in t:
        return True
    suspicious = [" rac{", "rac{", " imes", "\u000c", "\\ 4 \\", "\\ "]
    if any(x in t for x in suspicious):
        return True
    # Unbalanced display math delimiters.
    if t.count("\\[") != t.count("\\]"):
        return True
    if t.count("$$") % 2 != 0:
        return True
    # Very rough brace balance for candidate only.
    if abs(t.count("{") - t.count("}")) >= 2:
        return True
    return False


def is_generic_or_low_value(text: str) -> bool:
    low = plain_for_sim(text)
    raw_low = (text or "").strip().lower()
    if word_count(text) < 5:
        return True
    for pat in GENERIC_BAD_PATTERNS:
        if re.search(pat, raw_low):
            return True
    if re.search(r"^(therefore|thus|hence),?\s+(we\s+)?(can|will|need)", raw_low):
        return True
    if "standard form" in low and count_math_anchors(text) < 3:
        return True
    if "valid pairs" in low and count_math_anchors(text) < 3:
        return True
    return False


def has_future_reference_language(text: str) -> bool:
    low = (text or "").lower()
    return any(re.search(p, low) for p in FUTURE_REF_PATTERNS)


def _extract_equationish_units(text: str) -> List[str]:
    t = normalize_text(text)
    units: List[str] = []
    units += re.findall(r"\\\((.*?)\\\)", t, flags=re.S)
    units += re.findall(r"\\\[(.*?)\\\]", t, flags=re.S)
    for seg in re.split(r"[\n.;。；]", t):
        if "=" in seg or "\\equiv" in seg or "\\implies" in seg:
            units.append(seg)
    cleaned = []
    for u in units:
        u = re.sub(r"\s+", " ", u).strip()
        if 6 <= len(u) <= 220:
            cleaned.append(u)
    return cleaned



def _content_words(text: str) -> List[str]:
    toks = re.findall(r"[a-zA-Z0-9]+", plain_for_sim(text))
    stop = {"the","a","an","we","can","to","of","and","or","in","for","this","that","is","are","be","as","by","from","then","now","it","with"}
    return [t for t in toks if t not in stop and len(t) > 1]


def content_overlap_ratio(a: str, b: str) -> float:
    aa = set(_content_words(a))
    bb = set(_content_words(b))
    if not aa or not bb:
        return 0.0
    return len(aa & bb) / max(1, min(len(aa), len(bb)))


def candidate_units_already_in_text(cand_text: str, text: str) -> bool:
    cp = plain_for_sim(cand_text)
    tp = plain_for_sim(text)
    if len(cp) >= 18 and cp in tp:
        return True
    for unit in _extract_equationish_units(cand_text):
        up = plain_for_sim(unit)
        if len(up) >= 10 and up in tp:
            return True
    return False


def candidate_restates_target(cand_text: str, target: str) -> bool:
    if text_sim(cand_text, target) >= 0.64:
        return True
    if candidate_units_already_in_text(cand_text, target):
        return True
    if content_overlap_ratio(cand_text, target) >= 0.78 and count_math_anchors(cand_text) <= count_math_anchors(target):
        return True
    return False


def candidate_repeats_next_or_later(cand_text: str, next_text: str, suffix_text: str) -> bool:
    if text_sim(cand_text, next_text) >= 0.58:
        return True
    if candidate_units_already_in_text(cand_text, next_text):
        return True
    cp = plain_for_sim(cand_text)
    sp = plain_for_sim(suffix_text)
    if len(cp) >= 18 and cp in sp:
        return True
    for unit in _extract_equationish_units(cand_text):
        up = plain_for_sim(unit)
        if len(up) >= 10 and up in sp:
            return True
    return False


def bridge_has_executable_math_op(text: str) -> bool:
    low = (text or "").lower()
    op = re.search(r"\b(from|subtract|add|multiply|divide|substitute|substituting|expand|factor|combine|rearrange|isolate|simplify|replace|solve)\b", low)
    if not op:
        return False
    if "=" not in text and count_math_anchors(text) < 3:
        return False
    bad = ["theorem applies", "must be of the form", "we can express", "can express", "there are two cases", "have two cases", "maximum value condition"]
    if any(x in low for x in bad):
        return False
    return True


def extract_step_heading_and_body(seg: str) -> Tuple[str, str]:
    s = seg or ""
    m = re.match(r"^(\s*\d+\s*[\.)]\s*\*\*[^\n*]{2,100}\*\*:?\s*\n)", s)
    if m:
        return m.group(1), s[m.end():]
    m = re.match(r"^(\s*#{1,4}\s*(?:Step\s*)?\d+[^\n]*\n)", s, flags=re.I)
    if m:
        return m.group(1), s[m.end():]
    return "", s


def split_replacement_preserves_heading(target_segment: str, new_steps: List[str]) -> str:
    heading, _body = extract_step_heading_and_body(target_segment)
    replacement_body = "\n".join([x.strip() for x in new_steps if x and x.strip()]).strip()
    if heading:
        return heading.rstrip() + "\n" + replacement_body
    return replacement_body

def candidate_uses_future_text(original: str, spans: List[Span], target_idx: int, cand_text: str) -> bool:
    if target_idx < 0 or target_idx >= len(spans):
        return False
    suffix = original[spans[target_idx].end:]
    prefix_and_target = original[:spans[target_idx].end]

    cand_plain = plain_for_sim(cand_text)
    suffix_plain = plain_for_sim(suffix)
    prefix_plain = plain_for_sim(prefix_and_target)

    # If the entire candidate appears later but not earlier, it is future leakage.
    if len(cand_plain) >= 22 and cand_plain in suffix_plain and cand_plain not in prefix_plain:
        return True

    for unit in _extract_equationish_units(cand_text):
        up = plain_for_sim(unit)
        if len(up) >= 12 and up in suffix_plain and up not in prefix_plain:
            return True

    later_parts = [x.strip() for x in re.split(r"(?<=[.!?。])\s+|\n{1,}", suffix) if x.strip()]
    for part in later_parts:
        if len(part) >= 18 and text_sim(cand_text, part) >= 0.72:
            return True
    return False


def candidate_repeats_local_context(cand_text: str, target: str, prev_text: str, next_text: str) -> bool:
    if candidate_restates_target(cand_text, target):
        return True
    if text_sim(cand_text, next_text) >= 0.58:
        return True
    cp = plain_for_sim(cand_text)
    np = plain_for_sim(next_text)
    if len(cp) >= 18 and cp in np:
        return True
    if candidate_units_already_in_text(cand_text, next_text):
        return True
    return False


def candidate_is_destructive_replacement(target: str, cand_steps: List[str]) -> bool:
    joined = "\n".join(cand_steps)
    tw = word_count(target)
    jw = word_count(joined)
    if tw >= 45 and jw < max(18, int(0.45 * tw)):
        return True
    # If target has many math anchors, replacement must preserve most local anchors.
    ta = count_math_anchors(target)
    ja = count_math_anchors(joined)
    if ta >= 6 and ja < max(2, int(0.55 * ta)):
        return True
    return False


def is_valid_step_split_target(target: str) -> bool:
    if word_count(target) < 26:
        return False
    if count_math_anchors(target) < 4 and target.count("=") < 2:
        return False
    if is_generic_or_low_value(target):
        return False
    low = plain_for_sim(target)
    if re.search(r"\bat\s*\(?\d", low) and target.count("=") <= 2:
        return False
    return True


def is_valid_bridge_target(target: str, idx: int, n: int) -> bool:
    if idx <= 1:
        return False
    if idx >= n - 2:
        return False
    if is_setup_span(target, idx, n):
        return False
    if is_final_span(target):
        return False
    if count_math_anchors(target) < 3 and target.count("=") < 2:
        return False
    low = plain_for_sim(target)
    if any(x in low for x in ["we have two cases", "we will analyze", "finding suitable", "valid sequences"]):
        return False
    return True


def apply_candidate_span(original: str, spans: List[Span], target_idx: int, cand: Dict[str, Any]) -> Tuple[str, str]:
    target = spans[target_idx]
    typ = cand["type"]
    new_steps = [normalize_text(x) for x in cand.get("new_steps", []) if normalize_text(x)]

    if typ == "step_split":
        orig_seg = original[target.start:target.end]
        replacement = split_replacement_preserves_heading(orig_seg.strip("\n"), new_steps)
        leading = re.match(r"^\s*", orig_seg).group(0)
        trailing = re.search(r"\s*$", orig_seg).group(0)
        changed_region = leading + replacement.strip() + trailing
        fixed = original[:target.start] + changed_region + original[target.end:]
        return fixed, changed_region

    if typ == "bridge_insert":
        bridge = "\n\n" + new_steps[0].strip() + "\n"
        fixed = original[:target.end] + bridge + original[target.end:]
        return fixed, bridge

    if typ == "local_correct":
        replacement = new_steps[0].strip()
        orig_seg = original[target.start:target.end]
        leading = re.match(r"^\s*", orig_seg).group(0)
        trailing = re.search(r"\s*$", orig_seg).group(0)
        changed_region = leading + replacement + trailing
        fixed = original[:target.start] + changed_region + original[target.end:]
        return fixed, changed_region

    return original, ""


def gate_candidate(
    original: str,
    spans: List[Span],
    target_idx: int,
    cand: Dict[str, Any],
    allow_local_correct: bool,
) -> Tuple[bool, str, Dict[str, Any]]:
    typ = cand.get("type", "")
    new_steps = cand.get("new_steps", []) or []
    cand_text = "\n".join(new_steps)
    target = spans[target_idx].text
    prev_text = spans[target_idx - 1].text if target_idx - 1 >= 0 else ""
    next_text = spans[target_idx + 1].text if target_idx + 1 < len(spans) else ""
    suffix_text = original[spans[target_idx].end:]
    n = len(spans)

    meta = {
        "cand_words": word_count(cand_text),
        "target_words": word_count(target),
        "cand_anchors": count_math_anchors(cand_text),
        "target_anchors": count_math_anchors(target),
        "gap_type": cand.get("gap_type", ""),
        "why": cand.get("why", ""),
    }

    if typ not in ALLOWED_TYPES_DEFAULT and not (allow_local_correct and typ == "local_correct"):
        return False, "type_not_allowed", meta
    if not new_steps:
        return False, "empty_candidate", meta
    if has_corrupted_latex(cand_text):
        return False, "corrupted_latex", meta
    if has_future_reference_language(cand_text):
        return False, "future_reference_language", meta
    if is_generic_or_low_value(cand_text):
        return False, "generic_or_low_value", meta
    if word_count(cand_text) > 64:
        return False, "candidate_too_long", meta
    if word_count(cand_text) < 7:
        return False, "candidate_too_short", meta
    if candidate_repeats_local_context(cand_text, target, prev_text, next_text):
        return False, "repeats_local_context", meta
    if candidate_uses_future_text(original, spans, target_idx, cand_text):
        return False, "candidate_uses_future_text", meta
    if candidate_repeats_next_or_later(cand_text, next_text, suffix_text):
        return False, "repeats_next_or_later", meta

    if typ == "bridge_insert":
        if not is_valid_bridge_target(target, target_idx, n):
            return False, "invalid_bridge_target", meta
        if not bridge_has_executable_math_op(cand_text):
            return False, "bridge_not_executable_math_op", meta
        if candidate_restates_target(cand_text, target):
            return False, "bridge_restates_target", meta
        if text_sim(cand_text, prev_text + "\n" + target) >= 0.70:
            return False, "bridge_too_close_to_prior_context", meta

    if typ == "step_split":
        if not is_valid_step_split_target(target):
            return False, "invalid_step_split_target", meta
        if len(new_steps) != 2:
            return False, "step_split_not_two", meta
        if candidate_is_destructive_replacement(target, new_steps):
            return False, "destructive_step_split", meta
        if any(is_generic_or_low_value(x) for x in new_steps):
            return False, "low_value_split_part", meta
        joined = "\n".join(new_steps)
        if candidate_units_already_in_text(joined, target) and content_overlap_ratio(joined, target) >= 0.82:
            return False, "step_split_merely_extracts_existing_text", meta
        if text_sim(joined, target) >= 0.88:
            return False, "step_split_too_similar", meta
        if not re.search(r"\b(from|subtract|add|multiply|divide|substitute|expand|factor|combine|rearrange|simplif|isolate|then)\b", joined.lower()):
            return False, "step_split_no_operation_word", meta

    if typ == "local_correct":
        if not allow_local_correct:
            return False, "local_correct_disabled", meta
        if candidate_is_destructive_replacement(target, new_steps):
            return False, "destructive_local_correct", meta

    fixed, _changed_region = apply_candidate_span(original, spans, target_idx, cand)
    if not fixed.strip() or fixed == original:
        return False, "no_change", meta
    if has_boxed(original) and not has_boxed(fixed):
        return False, "lost_boxed", meta
    if len(fixed) > max(int(len(original) * 1.16), len(original) + 360):
        return False, "full_text_too_long", meta

    return True, "ok", meta


def score_candidate(spans: List[Span], target_idx: int, cand: Dict[str, Any], meta: Dict[str, Any]) -> float:
    typ = cand.get("type", "")
    target = spans[target_idx].text
    cand_text = "\n".join(cand.get("new_steps", []))
    sim = text_sim(cand_text, target)
    anchors = count_math_anchors(cand_text)
    cw = word_count(cand_text)

    score = 0.0
    if typ == "step_split":
        score += 0.45
        score += 0.16 * max(0.0, 1.0 - abs(sim - 0.58))
        if "=" in cand_text:
            score += 0.05
    elif typ == "bridge_insert":
        score += 0.32
        score += 0.20 if bridge_has_executable_math_op(cand_text) else 0.0
        score += 0.06 if anchors >= 3 else 0.0
    elif typ == "local_correct":
        score += 0.25

    score += min(0.12, anchors * 0.018)
    if 9 <= cw <= 44:
        score += 0.06
    if meta.get("gap_type") in {"dense_derivation", "missing_bridge", "notation_gap"}:
        score += 0.03
    if sim >= 0.72:
        score -= 0.18
    return float(score)


def get_local_window(original: str, spans: List[Span], target_idx: int, fixed: Optional[str] = None, radius: int = 1) -> str:
    arr_text = fixed if fixed is not None else original
    if fixed is None:
        left = spans[max(0, target_idx - radius)].start
        right = spans[min(len(spans) - 1, target_idx + radius)].end
        return original[left:right].strip()
    # For fixed string, offsets after edit may shift. Use simple preview around changed target content not exact.
    # Caller usually passes before local from original and after by re-splitting fixed.
    return arr_text[:2000].strip()


# -----------------------------
# Process one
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
    allow_local_correct: bool,
) -> Dict[str, Any]:
    q = str(item.get("question", "")).strip()
    existing_cot = extract_existing_cot(item)
    if not q or not existing_cot:
        raise ValueError("missing question or existing cot")

    spans = split_spans(existing_cot, max_spans=max(12, split_max_steps * 3))
    if len(spans) < 3:
        fixed_cot = existing_cot
        dbg = {
            "version": "v9_span_preserve_student_signal_v5_highprecision",
            "changed": False,
            "fallback": True,
            "reason": "too_few_spans",
            "base_n_steps": len(spans),
            "final_n_steps": len(spans),
            "base_words": word_count(existing_cot),
            "final_words": word_count(fixed_cot),
        }
        return build_train_record(item, fixed_cot, dbg)

    proxy_answer = str(item.get("gold_answer", "") or item.get("final_answer", "") or "").strip()
    if not proxy_answer:
        proxy_answer = extract_proxy_final_answer(existing_cot)

    student = get_student(student_model_path, student_device, student_dtype, student_max_source_len, student_max_target_len)
    targets = choose_targets(student, q, spans, proxy_answer, topk=target_topk, cons_samples=cons_samples)

    eval_infos: List[Dict[str, Any]] = []
    valid: List[Tuple[float, Dict[str, Any], int, Dict[str, Any], str, str]] = []
    actual_model_used = model

    for target in targets:
        tidx = int(target["idx"])
        prompt = build_prompt(q, spans, tidx, build_feedback(target))
        raw, actual_model_used = teacher_generate(prompt, model, fallback_model, temperature, top_p, max_tokens)
        cands = parse_candidates_json(raw, allow_local_correct=allow_local_correct)

        eval_infos.append({
            "target_idx": tidx,
            "target_1based": tidx + 1,
            "target_score": float(target.get("score", 0.0)),
            "target_text_preview": spans[tidx].text[:240],
            "raw_preview": raw[:400],
            "n_candidates": len(cands),
        })

        for cand in cands:
            ok, reason, meta = gate_candidate(existing_cot, spans, tidx, cand, allow_local_correct)
            score = score_candidate(spans, tidx, cand, meta) if ok else 0.0
            fixed, changed_region = apply_candidate_span(existing_cot, spans, tidx, cand) if ok else (existing_cot, "")
            accepted = bool(ok and fixed != existing_cot)

            info = {
                "target_idx": tidx,
                "target_1based": tidx + 1,
                "cand_type": cand.get("type"),
                "cand_steps": cand.get("new_steps", []),
                "gate_reason": reason,
                "accepted": accepted,
                "score": score,
                **meta,
            }
            eval_infos.append(info)

            min_score = 0.58 if cand.get("type") == "step_split" else 0.64
            if accepted and score >= min_score:
                valid.append((score, cand, tidx, meta, fixed, changed_region))
            elif accepted:
                info["accepted"] = False
                info["gate_reason"] = "score_below_highprecision_threshold"

    if valid:
        valid.sort(key=lambda x: x[0], reverse=True)
        best_score, best_cand, chosen_idx, best_meta, fixed_cot, changed_region = valid[0]
        changed = True
        reason = "best_valid_v9_span_v5_highprecision_candidate"
        chosen_type = best_cand.get("type", "keep")
        chosen_steps = best_cand.get("new_steps", [])
    else:
        fixed_cot = existing_cot
        changed = False
        reason = "no_valid_candidate_keep_original"
        chosen_type = "keep"
        chosen_steps = []
        chosen_idx = int(targets[0]["idx"]) if targets else -1
        best_score = 0.0
        best_meta = {}
        changed_region = ""

    # Local before/after for debug. Re-split fixed only for approximate local view.
    if 0 <= chosen_idx < len(spans):
        local_before = get_local_window(existing_cot, spans, chosen_idx, radius=1)
        # Use changed region plus neighbors by searching changed region in fixed.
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
        "version": "v9_span_preserve_student_signal_v5_highprecision",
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
        "chosen_meta": best_meta,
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
    parser.add_argument("--output_jsonl", type=str, default="/data/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_v9_span_preserve_student_signal_v5_highprecision.jsonl")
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
    parser.add_argument("--max_total_steps", type=int, default=18, help="Kept for CLI compatibility; v9 span-preserve does not truncate full solutions.")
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

    # StudentScorer holds a GPU model. Use num_workers=1 unless you are sure multiple threads are safe.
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
                args.allow_local_correct,
            ): item
            for item in pending
        }

        pbar = tqdm(total=len(pending), desc="Local step fix v9 span-v5-highprecision")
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
