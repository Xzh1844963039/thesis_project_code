# gap_repro/fix_existing_cot_local_step_v8_student_signal_minfix_bridge_safe_v5.py
# Bridge-safe v8 v5: high-precision minfix; accept only safe step_split / bridge_insert.

import argparse
import json
import math
import os
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Any, Tuple, Optional

from tqdm import tqdm
from llm_api import call_llm
from src.student_scorer import StudentScorer, StudentCfg
from src.step_metrics import analyze_steps_with_student


SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."

STUDENT = None
STUDENT_LOCK = threading.Lock()

CAND_TYPES = ["step_split", "bridge_insert"]
TYPE_BONUS = {
    "step_split": 0.36,
    "bridge_insert": 0.24,
}

VAGUE_BRIDGE_PATTERNS = [
    r"^thus,?\s+we\s+have\s+.+defined\s+in\s+terms\s+of\s+.+\.?$",
    r"^this\s+(shows|gives|leads to)\s+(the|a)\s+(result|expression|equation)\.?$",
    r"^we\s+can\s+now\s+(continue|proceed|solve|calculate)\.?$",
    r"^now\s+(calculate|compute|solve|substitute)\s+.+\.?$",
    r"^this\s+makes\s+the\s+problem\s+(easier|simpler|more manageable)\.?$",
    r"^the\s+next\s+step\s+is\s+straightforward\.?$",
    r"^therefore,?\s+the\s+relationship\s+is\s+clear\.?$",
]

CORRUPTED_LATEX_PATTERNS = [
    r"\x0b|\x0c|\t|\r",
    r"(?<![A-Za-z\\])rac\s*\{",
    r"(?<![A-Za-z\\])imes\b",
    r"(?<![A-Za-z\\])quad\b",
    r"(?<![A-Za-z\\])cdot\b",
    r"\\\s+[A-Za-z0-9]",
    r"\\\s*$",
]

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
    s = re.sub(r"[ \t]+\n", "\n", s)
    s = re.sub(r"\n[ \t]+", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def extract_existing_cot(item: Dict) -> str:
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


def count_math_anchors(text: str) -> int:
    if not text:
        return 0
    score = 0
    score += len(re.findall(r"\\[A-Za-z]+", text))
    score += len(re.findall(r"-?\d+(?:\.\d+)?", text))
    score += text.count("=")
    score += text.count("^")
    score += text.count("_")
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
    for sym in ["\\frac", "\\sqrt", "^", "_"]:
        if sym in text:
            toks.append(sym)
    return toks


def local_anchor_overlap(a: str, b: str) -> float:
    aa = set(extract_anchor_tokens(a))
    bb = set(extract_anchor_tokens(b))
    if not aa:
        return 1.0
    return len(aa & bb) / max(1, len(aa))


def extract_proxy_answer(item: Dict, existing_cot: str) -> str:
    for k in ["gold_answer", "final_answer", "answer_value"]:
        v = str(item.get(k, "") or "").strip()
        if v:
            return v
    boxed = extract_last_boxed(existing_cot)
    if boxed:
        return boxed
    m = re.search(r"(Final Answer|Answer)\s*[:：]\s*([^\n\r]+)", existing_cot, flags=re.I)
    if m:
        return m.group(2).strip()
    nums = re.findall(r"(-?\d+\s*/\s*\d+|-?\d+\.\d+|-?\d+)", existing_cot)
    return nums[-1].strip() if nums else ""


def is_answer_or_tail_step(step: str) -> bool:
    low = (step or "").lower()
    if has_boxed(step):
        return True
    cues = [
        "final answer", "the answer is", "therefore the answer", "thus the answer",
        "hence the answer", "so the answer", "we get the answer", "the final result is",
        "putting the final answer", "boxed{",
    ]
    return any(x in low for x in cues)


def has_empty_display_math(text: str) -> bool:
    return bool(re.search(r"\\\[\s*\\\]", text or ""))


def latex_balance_ok(text: str) -> bool:
    if not text:
        return False
    if has_empty_display_math(text):
        return False
    pairs = [(r"\[", r"\]"), (r"\(", r"\)")]
    for left, right in pairs:
        if len(re.findall(re.escape(left), text)) != len(re.findall(re.escape(right), text)):
            return False
    # candidate should not introduce obviously broken brace balance
    if text.count("{") != text.count("}"):
        return False
    if text.count("\\left") != text.count("\\right"):
        return False
    return True


def looks_truncated(text: str) -> bool:
    t = normalize_text(text)
    if not t:
        return True
    bad_endings = ["\\frac", "\\sqrt", "\\left", "\\right", "\\ln(", "\\log(", "+", "-", "=", "\\", "(", "[", "{"]
    if any(t.endswith(x) for x in bad_endings):
        return True
    if re.search(r"\\(?:ln|log|sqrt)\s*\([^)]*$", t):
        return True
    if re.search(r"\b(and|or|because|since|where|with|then|so|thus)\s*$", t, flags=re.I):
        return True
    return False


def looks_like_fragment(text: str) -> bool:
    t = normalize_text(text)
    low = t.lower()
    if not t:
        return True
    if re.match(r"^\d+\s*:\s*", t):
        return True
    if t.startswith("#"):
        return True
    bad_phrases = ["real candidate", "not empty", "no markdown", "same as above", "none", "n/a", "null"]
    if any(x in low for x in bad_phrases):
        return True
    if word_count(t) <= 3 and count_math_anchors(t) == 0:
        return True
    return False


def has_markdown_damage(text: str) -> bool:
    t = normalize_text(text)
    if re.search(r"(^|\s)#{1,6}\s+", t):
        return True
    if "**" in t or re.search(r"(^|\s)\*[^\s]", t):
        return True
    return False


def has_corrupted_latex(text: str) -> bool:
    if not text:
        return False
    for pat in CORRUPTED_LATEX_PATTERNS:
        if re.search(pat, text):
            return True
    if re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", text):
        return True
    return False


def normalized_content_tokens(text: str) -> List[str]:
    t = normalize_text(text).lower()
    t = t.replace("\\cdot", "*").replace("\\times", "*")
    t = re.sub(r"\\[a-zA-Z]+", " ", t)
    return re.findall(r"[a-z0-9]+", t)


def compact_token_string(text: str) -> str:
    return " ".join(normalized_content_tokens(text))


def token_jaccard(a: str, b: str) -> float:
    aa, bb = set(normalized_content_tokens(a)), set(normalized_content_tokens(b))
    if not aa or not bb:
        return 0.0
    return len(aa & bb) / max(1, len(aa | bb))


def candidate_duplicates_existing(local_text: str, base_steps: List[str], target_idx: int) -> bool:
    toks = normalized_content_tokens(local_text)
    if len(toks) < 5:
        return False
    compact_local = " ".join(toks)
    local_set = set(toks)
    for i, step in enumerate(base_steps):
        step_toks = normalized_content_tokens(step)
        if not step_toks:
            continue
        compact_step = " ".join(step_toks)
        if compact_local == compact_step:
            return True
        if len(toks) >= 6 and compact_local in compact_step:
            return True
        overlap = len(local_set & set(step_toks)) / max(1, len(local_set))
        if overlap >= 0.82 and token_jaccard(local_text, step) >= 0.52:
            return True
        if too_similar(local_text, step):
            return True
    return False


def replacement_too_destructive(target_step: str, local_text: str, typ: str) -> bool:
    if typ not in {"step_split", "var_clarify", "local_simplify"}:
        return False
    tw = max(1, word_count(target_step))
    lw = max(1, word_count(local_text))
    ratio = lw / tw
    if tw >= 55 and ratio < 0.65:
        return True
    if tw >= 90 and ratio < 0.78:
        return True
    if count_math_anchors(target_step) >= 5 and local_anchor_overlap(target_step, local_text) < 0.35:
        return True
    return False

def looks_vague_bridge(text: str) -> bool:
    low = re.sub(r"\s+", " ", normalize_text(text).lower()).strip()
    if not low:
        return True
    for pat in VAGUE_BRIDGE_PATTERNS:
        if re.match(pat, low, flags=re.I):
            return True
    # bridge without any concrete token is usually useless
    if count_math_anchors(text) == 0 and word_count(text) < 10:
        if any(x in low for x in ["thus", "therefore", "this shows", "we have", "it follows"]):
            return True
    return False


def too_similar(a: str, b: str) -> bool:
    aa = re.sub(r"\s+", " ", normalize_text(a).lower()).strip()
    bb = re.sub(r"\s+", " ", normalize_text(b).lower()).strip()
    if not aa or not bb:
        return False
    if aa == bb:
        return True
    short, long = sorted([aa, bb], key=len)
    if len(short) >= 35 and short in long and len(short) / max(1, len(long)) > 0.72:
        return True
    sa = set(re.findall(r"[a-zA-Z0-9]+", aa))
    sb = set(re.findall(r"[a-zA-Z0-9]+", bb))
    if len(sa | sb) >= 8 and len(sa & sb) / max(1, len(sa | sb)) > 0.86:
        return True
    return False


def has_obvious_duplicate_neighbor(steps: List[str]) -> bool:
    clean = [x for x in steps if normalize_text(x)]
    for a, b in zip(clean, clean[1:]):
        if too_similar(a, b):
            return True
    return False


def line_is_display_math_start(line: str) -> bool:
    t = line.strip()
    return t.startswith("\\[") or t.startswith("$$")


def line_is_display_math_end(line: str) -> bool:
    t = line.strip()
    return t.endswith("\\]") or t.endswith("$$")


def protect_math_blocks_to_units(text: str) -> List[str]:
    """Return coarse units while keeping display-math blocks intact."""
    lines = [x.rstrip() for x in normalize_text(text).split("\n")]
    units = []
    buf = []
    in_display = False
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        starts = line_is_display_math_start(line) or ("\\[" in line and "\\]" not in line)
        ends = line_is_display_math_end(line) or ("\\]" in line and "\\[" not in line)
        if in_display:
            buf.append(line)
            if ends:
                units.append("\n".join(buf).strip())
                buf = []
                in_display = False
            continue
        if starts and not ends:
            if buf:
                units.append(" ".join(buf).strip())
                buf = []
            buf.append(line)
            in_display = True
            continue
        # keep standalone display equations as their own unit when line is mostly math
        if (line.startswith("\\[") and line.endswith("\\]")) or (line.startswith("$$") and line.endswith("$$")):
            if buf:
                units.append(" ".join(buf).strip())
                buf = []
            units.append(line)
        else:
            buf.append(line)
    if buf:
        units.append("\n".join(buf).strip() if in_display else " ".join(buf).strip())
    return [u for u in units if u]


def sentence_split_keep_math(text: str) -> List[str]:
    units = protect_math_blocks_to_units(text)
    out = []
    for u in units:
        if line_is_display_math_start(u.strip()):
            out.append(u)
            continue
        # split after sentence punctuation, but avoid decimal numbers
        parts = re.split(r"(?<=[.!?。])\s+(?=[A-Z0-9\\])", u)
        out.extend([p.strip() for p in parts if p.strip()])
    return out


def merge_tiny_steps(steps: List[str]) -> List[str]:
    merged = []
    for s in steps:
        s = normalize_text(s)
        if not s:
            continue
        if merged and (word_count(s) <= 3 and count_math_anchors(s) == 0):
            merged[-1] = normalize_text(merged[-1] + " " + s)
        elif merged and line_is_display_math_start(s) and merged[-1].endswith(":"):
            merged[-1] = normalize_text(merged[-1] + "\n" + s)
        else:
            merged.append(s)
    return merged


def split_unit_by_markers(unit: str) -> List[str]:
    """Split only at strong logical markers.

    v2/v3 over-split because bullets, formulas, and short list items were treated as
    independent reasoning steps. For this task, a "step" should be a larger local
    reasoning block, not every markdown line.
    """
    u = normalize_text(unit)
    if not u:
        return []
    if line_is_display_math_start(u):
        return [u]

    strong = re.split(
        r"(?=(?:^|\n)\s*(?:#{1,4}\s*)?(?:Step\s*\d+\s*[:.]|###\s*Step\s*\d+|\d+\.\s*\*\*[^\n]{2,80}\*\*))",
        u,
    )
    strong = [normalize_text(x) for x in strong if normalize_text(x)]
    if len(strong) >= 2:
        return strong

    if word_count(u) > 170:
        parts = re.split(
            r"(?=\b(?:Next,|Now,|Then,|Thus,|Therefore,|Hence,|Finally,|Substituting|Rearranging|Combining|Solving)\b)",
            u,
        )
        parts = [normalize_text(x) for x in parts if normalize_text(x)]
        if 2 <= len(parts) <= 6 and all(word_count(x) >= 25 for x in parts[:-1]):
            return parts
    return [u]


def refine_steps(steps: List[str]) -> List[str]:
    out = []
    for s in steps:
        out.extend(split_unit_by_markers(s))
    merged = []
    for s in out:
        s = normalize_text(s)
        if not s:
            continue
        if merged and (word_count(s) <= 8 and count_math_anchors(s) <= 1):
            merged[-1] = normalize_text(merged[-1] + " " + s)
        elif merged and line_is_display_math_start(s):
            merged[-1] = normalize_text(merged[-1] + "\n" + s)
        else:
            merged.append(s)
    return merged


def split_steps(text: str, split_max_steps: int = 12) -> List[str]:
    """Stable coarse splitter.

    Target behavior: most CoTs should be around 5--14 reasoning blocks. We do not
    treat every markdown bullet or formula as an independent step.
    """
    text = normalize_text(text)
    if not text:
        return []

    parts = re.split(
        r"(?=(?:^|\n)\s*(?:#{1,4}\s*)?(?:Step\s*\d+\s*[:.]|###\s*Step\s*\d+|\d+\.\s*\*\*[^\n]{2,80}\*\*))",
        text,
    )
    parts = [normalize_text(x) for x in parts if normalize_text(x)]
    if len(parts) >= 3:
        return refine_steps(parts)

    units = protect_math_blocks_to_units(text)
    units = refine_steps(units)
    if len(units) >= 3:
        return units

    sents = sentence_split_keep_math(text)
    sents = [normalize_text(x) for x in sents if normalize_text(x)]
    if len(sents) >= 3:
        blocks = []
        buf = []
        wc = 0
        for sent in sents:
            buf.append(sent)
            wc += word_count(sent)
            if wc >= 70:
                blocks.append(normalize_text(" ".join(buf)))
                buf = []
                wc = 0
        if buf:
            blocks.append(normalize_text(" ".join(buf)))
        if len(blocks) >= 2:
            return blocks

    return [text]


# ============================================================
# Student scorer / target selection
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


def safe_float(x, default=0.0) -> float:
    try:
        v = float(x)
        if math.isnan(v) or math.isinf(v):
            return default
        return v
    except Exception:
        return default


def v3_like_score(step: str, idx: int, n_steps: int) -> float:
    words = word_count(step)
    anchors = count_math_anchors(step)
    low = step.lower()
    score = min(words / 40.0, 2.5)
    if anchors >= 3:
        score += 1.0
    if "=" in step:
        score += 0.6
    if any(x in low for x in ["therefore", "thus", "hence", "so", "it follows"]):
        score += 0.65
    if any(x in low for x in ["obviously", "clearly", "directly", "immediately"]):
        score += 0.9
    pos = idx / max(1, n_steps - 1)
    score += 0.45 * pos
    if is_answer_or_tail_step(step):
        score -= 5.0
    elif idx == n_steps - 1:
        score -= 3.0
    elif idx == n_steps - 2:
        score -= 1.6
    return score


def choose_targets(student: StudentScorer, question: str, steps: List[str], proxy_answer: str, topk: int) -> List[Dict[str, Any]]:
    try:
        with STUDENT_LOCK:
            infos = analyze_steps_with_student(student, question, steps, proxy_answer, cons_samples=0)
    except Exception:
        infos = [{} for _ in steps]
    if not infos or len(infos) != len(steps):
        infos = [{} for _ in steps]

    candidates = []
    n = len(steps)
    for i, s in enumerate(steps):
        if is_answer_or_tail_step(s):
            continue
        info = infos[i] if i < len(infos) else {}
        heur = v3_like_score(s, i, n)
        delta = max(0.0, safe_float(info.get("delta_ans_ppl", 0.0), 0.0))
        ent = max(0.0, safe_float(info.get("step_entropy", 0.0), 0.0))
        jump = max(0.0, safe_float(info.get("jump_score", 0.0), 0.0))
        margin = safe_float(info.get("step_margin", 0.0), 0.0)
        student_signal = 0.70 * delta + 0.25 * ent + 0.20 * jump - 0.08 * margin
        score = 0.70 * heur + 0.75 * student_signal
        candidates.append({"idx": i, "score": score, "heur": heur, "student_signal": student_signal, "step_info": info})
    candidates.sort(key=lambda x: x["score"], reverse=True)
    if candidates:
        return candidates[:max(1, topk)]
    # not hard-ban last 3 steps; dynamically fall back to any non-answer step
    fallback = [{"idx": i, "score": 0.0, "heur": 0.0, "student_signal": 0.0, "step_info": {}}
                for i, s in enumerate(steps) if not is_answer_or_tail_step(s)]
    return fallback[:1]


# ============================================================
# Teacher prompt / parse
# ============================================================
def build_feedback(target: Dict[str, Any]) -> str:
    info = target.get("step_info", {}) or {}
    return (
        f"- step_entropy={safe_float(info.get('step_entropy', 0.0), 0.0):.4f}\n"
        f"- step_margin={safe_float(info.get('step_margin', 0.0), 0.0):.4f}\n"
        f"- delta_ans_ppl={safe_float(info.get('delta_ans_ppl', 0.0), 0.0):.4f}\n"
        f"- jump_score={safe_float(info.get('jump_score', 0.0), 0.0):.4f}\n"
        "Interpretation: the smaller student model may have difficulty following this local reasoning step. "
        "Make only a small local improvement."
    )


def build_prompt(question: str, steps: List[str], target_idx: int, feedback: str) -> str:
    step_block = "\n".join([f"Step {i + 1}: {s}" for i, s in enumerate(steps)])
    target_step = steps[target_idx]
    prev_text = "\n".join([f"Step {i + 1}: {steps[i]}" for i in range(max(0, target_idx - 2), target_idx)]) or "(empty)"
    next_text = "\n".join([f"Step {i + 1}: {steps[i]}" for i in range(target_idx + 1, min(len(steps), target_idx + 3))]) or "(empty)"
    return f"""
You are repairing ONE local interior step of an existing math chain-of-thought.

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

Return JSON only with exactly these four string fields:
{{
  "step_split": "...",
  "bridge_insert": "...",
  "var_clarify": "...",
  "local_simplify": "..."
}}

Meaning of each field:
- step_split: split the target step into 2 short complete steps using " || " between them.
- bridge_insert: one short concrete bridge step to insert AFTER the target step.
- var_clarify: one concise replacement for the target step that clarifies variables or substitutions.
- local_simplify: one concise replacement for the target step that makes the reasoning easier to follow.

Rules:
- Keep every candidate local; do not rewrite the whole solution.
- Do not edit, mention, or create the final boxed answer.
- Preserve equations, numbers, variables, and mathematical meaning.
- bridge_insert must contain concrete mathematical content, not a generic sentence.
- Do not output empty display math like \\[ \\].
- Do not put markdown headings or bullets in candidates.
- Do not output incomplete LaTeX.
- The output must be valid JSON only.
""".strip()


def teacher_generate(prompt: str, model: str, fallback_model: str, temperature: float, top_p: float, max_tokens: int, retries: int = 3) -> Tuple[str, str]:
    models = [model]
    if fallback_model and fallback_model.strip() and fallback_model != model:
        models.append(fallback_model)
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
        time.sleep(1.2 * (k + 1))
    if last_err:
        raise last_err
    return "", model


def clean_candidate_text(s: str) -> str:
    s = normalize_text(str(s or ""))
    s = re.sub(r"^Step\s*\d+\s*[:：.]\s*", "", s, flags=re.I).strip()
    s = re.sub(r"^\d+[.)]\s*", "", s).strip()
    s = re.sub(r"^[\-•*]\s*", "", s).strip()
    s = re.sub(r"[ \t]+", " ", s).strip()
    return s


def parse_candidates_json(raw: str) -> List[Dict[str, Any]]:
    txt = normalize_text(raw)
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
        val = obj.get(typ, "")
        if not isinstance(val, str):
            continue
        val = normalize_text(val)
        if not val:
            continue
        if typ == "step_split":
            parts = [clean_candidate_text(x) for x in val.split("||")]
            parts = [x for x in parts if x]
            if len(parts) >= 2:
                out.append({"type": typ, "new_steps": parts[:2]})
        else:
            one = clean_candidate_text(val)
            if one:
                out.append({"type": typ, "new_steps": [one]})
    return out


# ============================================================
# Apply / gate / score
# ============================================================
def is_safe_bridge_insert_position(base_steps: List[str], target_idx: int) -> Tuple[bool, str]:
    target = base_steps[target_idx] if 0 <= target_idx < len(base_steps) else ""
    nxt = base_steps[target_idx + 1] if target_idx + 1 < len(base_steps) else ""
    prev = base_steps[target_idx - 1] if target_idx - 1 >= 0 else ""
    if is_answer_or_tail_step(target):
        return False, "target_is_answer_tail"
    if nxt and is_answer_or_tail_step(nxt):
        return False, "insert_before_answer_tail"
    if has_empty_display_math(target) or has_empty_display_math(nxt) or has_empty_display_math(prev):
        return False, "near_empty_display_math"
    # avoid inserting between a textual colon and the formula it introduces
    if target.strip().endswith(":") and (nxt.strip().startswith("\\[") or nxt.strip().startswith("$$") or re.match(r"^[-+]?\d|^[a-zA-Z]\s*=", nxt.strip())):
        return False, "colon_before_formula"
    if not latex_balance_ok(target):
        return False, "target_bad_latex_balance"
    if nxt and not latex_balance_ok(nxt):
        return False, "next_bad_latex_balance"
    return True, "ok"


def apply_candidate(base_steps: List[str], target_idx: int, cand: Dict[str, Any], max_total_steps: int) -> List[str]:
    typ = cand.get("type", "")
    new_units = [normalize_text(x) for x in cand.get("new_steps", []) if normalize_text(x)]
    if not new_units:
        return base_steps[:]
    if typ == "bridge_insert":
        out = base_steps[:target_idx + 1] + new_units + base_steps[target_idx + 1:]
    elif typ in {"step_split", "var_clarify", "local_simplify"}:
        out = base_steps[:target_idx] + new_units + base_steps[target_idx + 1:]
    else:
        out = base_steps[:]
    # Do not cap the whole solution; only reject edits that add too many local steps.
    if len(out) > len(base_steps) + 2:
        return base_steps[:]
    return out



def bridge_looks_like_restatement(local_text: str, target_step: str, next_step: str, prev_step: str = "") -> bool:
    ltoks = normalized_content_tokens(local_text)
    if len(ltoks) < 6:
        return False
    local_set = set(ltoks)
    local_seq = " ".join(ltoks)
    for ctx in [target_step, next_step, prev_step]:
        if not ctx:
            continue
        ctoks = normalized_content_tokens(ctx)
        if not ctoks:
            continue
        ctx_seq = " ".join(ctoks)
        contained = len(local_set & set(ctoks)) / max(1, len(local_set))
        jac = token_jaccard(local_text, ctx)
        if contained >= 0.72 and jac >= 0.42:
            return True
        if len(local_seq) >= 30 and (local_seq in ctx_seq or ctx_seq in local_seq):
            return True
    return False

def local_candidate_gate(base_steps: List[str], target_idx: int, cand: Dict[str, Any]) -> Tuple[bool, str]:
    typ = cand.get("type", "")
    new_steps = cand.get("new_steps", [])
    local_text = join_steps(new_steps)
    target_step = base_steps[target_idx]
    prev_step = base_steps[target_idx - 1] if target_idx - 1 >= 0 else ""
    next_step = base_steps[target_idx + 1] if target_idx + 1 < len(base_steps) else ""

    if typ not in {"step_split", "bridge_insert"}:
        return False, "disabled_candidate_type_v5"
    if not new_steps or not local_text:
        return False, "empty_candidate"
    if has_corrupted_latex(local_text):
        return False, "corrupted_latex_escape"
    if has_markdown_damage(local_text):
        return False, "markdown_damage"
    if replacement_too_destructive(target_step, local_text, typ):
        return False, "replacement_too_destructive"
    if is_answer_or_tail_step(target_step):
        return False, "target_is_answer_tail"
    if any(is_answer_or_tail_step(x) for x in new_steps):
        return False, "candidate_mentions_answer_tail"
    if has_empty_display_math(local_text):
        return False, "empty_display_math"
    if not latex_balance_ok(local_text):
        return False, "bad_latex_balance"
    if looks_truncated(local_text):
        return False, "looks_truncated"
    if any(looks_like_fragment(x) for x in new_steps):
        return False, "looks_like_fragment"

    local_words = word_count(local_text)
    target_words = word_count(target_step)
    # Replacing a huge reasoning block is risky; allow replacement-style edits only on small/medium local blocks.
    if typ in {"var_clarify", "local_simplify"} and target_words > 80:
        return False, "target_too_long_for_replacement"
    if typ == "step_split" and target_words > 120:
        return False, "target_too_long_for_split"
    if typ == "step_split":
        if len(new_steps) != 2:
            return False, "bad_step_split_count"
        if any(word_count(x) < 4 for x in new_steps):
            return False, "split_part_too_short"
        if local_words > 75:
            return False, "split_too_long"
        # split should preserve a reasonable amount of original anchors
        if count_math_anchors(target_step) >= 3 and local_anchor_overlap(target_step, local_text) < 0.20:
            return False, "split_lost_target_anchors"
    else:
        if local_words < 5:
            return False, "candidate_too_short"
        if local_words > 55:
            return False, "candidate_too_long"

    if typ == "bridge_insert":
        ok, reason = is_safe_bridge_insert_position(base_steps, target_idx)
        if not ok:
            return False, reason
        if looks_vague_bridge(local_text):
            return False, "vague_bridge"
        if bridge_looks_like_restatement(local_text, target_step, next_step, prev_step):
            return False, "bridge_restates_neighbor"
        if too_similar(local_text, target_step) or too_similar(local_text, next_step) or too_similar(local_text, prev_step):
            return False, "duplicate_bridge_neighbor"
        if candidate_duplicates_existing(local_text, base_steps, target_idx):
            return False, "duplicate_existing_content"
        if local_words > 32:
            return False, "bridge_too_long"
        has_concrete_math = bool(re.search(r"-?\d|=|\\[A-Za-z]+|\b[a-zA-Z]\b", local_text))
        relation = max(local_anchor_overlap(target_step, local_text), local_anchor_overlap(next_step, local_text) if next_step else 0.0)
        if relation < 0.08:
            return False, "bridge_not_grounded"
        if relation > 0.88 and local_words > 10:
            return False, "bridge_too_close_to_neighbor"
        if not has_concrete_math:
            return False, "bridge_no_concrete_math"
    else:
        overlap = local_anchor_overlap(target_step, local_text)
        if count_math_anchors(target_step) >= 2 and overlap < 0.08:
            return False, "anchor_too_low"
        if too_similar(local_text, target_step) and typ != "step_split":
            return False, "no_meaningful_change"
        for j, st in enumerate(base_steps):
            if j == target_idx:
                continue
            if token_jaccard(local_text, st) >= 0.78 or too_similar(local_text, st):
                return False, "duplicates_other_existing_step"

    return True, "ok"


def global_edit_gate(base_steps: List[str], edited_steps: List[str], max_total_steps: int) -> Tuple[bool, str]:
    base_text = join_steps(base_steps)
    new_text = join_steps(edited_steps)
    if not new_text:
        return False, "blank_final"
    if new_text == base_text:
        return False, "unchanged"
    # max_total_steps is NOT a cap on the whole solution. Long original CoTs are allowed;
    # only reject edits that add too many local steps.
    if len(edited_steps) > len(base_steps) + 2:
        return False, "too_many_added_steps"
    if has_empty_display_math(new_text):
        return False, "final_empty_display_math"
    if not latex_balance_ok(new_text):
        return False, "final_bad_latex_balance"
    if has_boxed(base_text) and not has_boxed(new_text):
        return False, "lost_boxed"
    bw = max(1, word_count(base_text))
    nw = word_count(new_text)
    ratio = nw / bw
    if ratio < 0.88:
        return False, "too_short_global"
    if ratio > 1.18:
        return False, "too_long_global"
    if has_obvious_duplicate_neighbor(edited_steps):
        return False, "duplicate_neighbor"
    return True, "ok"


def cheap_candidate_score(base_steps: List[str], target_idx: int, cand: Dict[str, Any], target_score: float) -> Tuple[float, Dict[str, Any]]:
    typ = cand.get("type", "")
    local_text = join_steps(cand.get("new_steps", []))
    target_step = base_steps[target_idx]
    next_step = base_steps[target_idx + 1] if target_idx + 1 < len(base_steps) else ""
    if typ == "bridge_insert":
        overlap = max(local_anchor_overlap(target_step, local_text), local_anchor_overlap(next_step, local_text) if next_step else 0.0)
    else:
        overlap = local_anchor_overlap(target_step, local_text)
    overlap_score = min(1.0, overlap)
    orig_words = max(1, word_count(target_step))
    local_words = max(1, word_count(local_text))
    length_ratio = local_words / orig_words
    length_score = 1.0 - min(1.0, abs(length_ratio - 1.0))
    if typ == "bridge_insert":
        length_score = 0.85 if 6 <= local_words <= 35 else 0.35
    type_bonus = TYPE_BONUS.get(typ, 0.0)
    has_equation = 1.0 if ("=" in local_text or re.search(r"\\[A-Za-z]+|-?\d", local_text)) else 0.0
    score = 0.42 * overlap_score + 0.20 * length_score + 0.20 * type_bonus + 0.12 * has_equation + 0.06 * min(1.0, max(0.0, target_score) / 5.0)
    return score, {
        "overlap_score": overlap_score,
        "length_ratio_local": length_ratio,
        "length_score": length_score,
        "type_bonus": type_bonus,
        "has_equation": bool(has_equation),
        "target_score": target_score,
    }


def accept_candidate(cand_type: str, score: float) -> bool:
    # High-precision v5: changed ratio can be low; accepted edits should be clean.
    if cand_type == "bridge_insert":
        return score >= 0.64
    if cand_type == "step_split":
        return score >= 0.62
    return False


# ============================================================
# Record builders
# ============================================================
def build_train_record(item: Dict, question: str, fixed_cot: str, debug_info: Dict) -> Dict:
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


def keep_record(item: Dict, question: str, existing_cot: str, reason: str, extra_debug: Optional[Dict] = None) -> Dict:
    steps = split_steps(existing_cot)
    debug = {
        "version": "v8_student_signal_minfix_bridge_safe_v5",
        "changed": False,
        "fallback": True,
        "reason": reason,
        "chosen_candidate_type": "keep",
        "chosen_candidate_steps": [],
        "chosen_target_idx": -1,
        "chosen_target_1based": -1,
        "chosen_score": 0.0,
        "chosen_meta": {},
        "base_n_steps": len(steps),
        "final_n_steps": len(steps),
        "base_words": word_count(existing_cot),
        "final_words": word_count(existing_cot),
        "candidate_eval_infos": [],
    }
    if extra_debug:
        debug.update(extra_debug)
    return build_train_record(item, question, existing_cot, debug)


# ============================================================
# Main per-sample logic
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
    question = str(item.get("question", "") or "").strip()
    existing_cot = extract_existing_cot(item)
    if not question or not existing_cot:
        return keep_record(item, question, existing_cot, "missing_question_or_cot")

    base_steps = split_steps(existing_cot, split_max_steps=split_max_steps)
    if len(base_steps) < 3:
        # This should now be rare. Keep the original without throwing, but expose the real reason.
        return keep_record(item, question, existing_cot, "too_few_steps_after_robust_split")

    # Do NOT truncate or reject a sample just because the parsed solution has many steps.
    # max_total_steps is only an edit-budget parameter checked inside global_edit_gate.
    working_steps = base_steps[:]

    proxy_answer = extract_proxy_answer(item, existing_cot)
    try:
        student = get_student(student_model_path, student_device, student_dtype, student_max_source_len, student_max_target_len)
    except Exception as e:
        return keep_record(item, question, existing_cot, "student_load_failed_keep_original", {"error": str(e)[:500]})

    targets = choose_targets(student, question, working_steps, proxy_answer, topk=target_topk)
    if not targets:
        return keep_record(item, question, existing_cot, "no_safe_target_keep_original")

    all_eval_infos = []
    valid = []
    for target in targets:
        target_idx = int(target["idx"])
        if target_idx < 0 or target_idx >= len(working_steps):
            continue
        if is_answer_or_tail_step(working_steps[target_idx]):
            all_eval_infos.append({"target_idx": target_idx, "target_1based": target_idx + 1, "skip_reason": "target_is_answer_tail"})
            continue

        prompt = build_prompt(question, working_steps, target_idx, build_feedback(target))
        try:
            raw, actual_model = teacher_generate(prompt, model, fallback_model, temperature, top_p, max_tokens, retries=3)
        except Exception as e:
            all_eval_infos.append({"target_idx": target_idx, "target_1based": target_idx + 1, "teacher_error": str(e)[:500]})
            continue

        cands = parse_candidates_json(raw)
        all_eval_infos.append({
            "target_idx": target_idx,
            "target_1based": target_idx + 1,
            "target_score": float(target.get("score", 0.0)),
            "actual_model": actual_model,
            "raw_preview": raw[:300],
            "n_candidates": len(cands),
        })

        for cand in cands:
            local_ok, local_reason = local_candidate_gate(working_steps, target_idx, cand)
            if not local_ok:
                all_eval_infos.append({
                    "target_idx": target_idx,
                    "target_1based": target_idx + 1,
                    "cand_type": cand.get("type", ""),
                    "cand_steps": cand.get("new_steps", []),
                    "gate": "local",
                    "gate_reason": local_reason,
                })
                continue

            edited_steps = apply_candidate(working_steps, target_idx, cand, max_total_steps=max_total_steps)
            global_ok, global_reason = global_edit_gate(working_steps, edited_steps, max_total_steps=max_total_steps)
            if not global_ok:
                all_eval_infos.append({
                    "target_idx": target_idx,
                    "target_1based": target_idx + 1,
                    "cand_type": cand.get("type", ""),
                    "cand_steps": cand.get("new_steps", []),
                    "gate": "global",
                    "gate_reason": global_reason,
                })
                continue

            score, meta = cheap_candidate_score(working_steps, target_idx, cand, target_score=float(target.get("score", 0.0)))
            accepted = accept_candidate(cand.get("type", ""), score)
            all_eval_infos.append({
                "target_idx": target_idx,
                "target_1based": target_idx + 1,
                "cand_type": cand.get("type", ""),
                "cand_steps": cand.get("new_steps", []),
                "cheap_score": score,
                "accepted": accepted,
                **meta,
            })
            if accepted:
                valid.append((score, cand, edited_steps, meta, target_idx))

    if not valid:
        return keep_record(item, question, existing_cot, "no_valid_candidate_keep_original", {
            "version": "v8_student_signal_minfix_bridge_safe_v5",
            "candidate_eval_infos": all_eval_infos,
            "base_n_steps": len(working_steps),
            "final_n_steps": len(working_steps),
            "base_words": word_count(join_steps(working_steps)),
            "final_words": word_count(join_steps(working_steps)),
        })

    valid.sort(key=lambda x: x[0], reverse=True)
    best_score, best_cand, best_steps, best_meta, chosen_target_idx = valid[0]
    fixed_cot = join_steps(best_steps)
    debug = {
        "version": "v8_student_signal_minfix_bridge_safe_v5",
        "changed": True,
        "fallback": False,
        "reason": "best_valid_bridge_safe_candidate",
        "chosen_candidate_type": best_cand.get("type", ""),
        "chosen_candidate_steps": best_cand.get("new_steps", []),
        "chosen_target_idx": chosen_target_idx,
        "chosen_target_1based": chosen_target_idx + 1,
        "chosen_score": best_score,
        "chosen_meta": best_meta,
        "base_n_steps": len(working_steps),
        "final_n_steps": len(best_steps),
        "base_words": word_count(join_steps(working_steps)),
        "final_words": word_count(fixed_cot),
        "candidate_eval_infos": all_eval_infos,
    }
    return build_train_record(item, question, fixed_cot, debug)


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_jsonl", type=str, default="/data/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_final.jsonl")
    parser.add_argument("--output_jsonl", type=str, default="/data/xzh/gap_repro/data/srft_openr1_math_46k_fixed100_gpt4omini_cot_v8_student_signal_minfix_bridge_safe_v5.jsonl")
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

    print(f"Loaded rows: {len(rows)}")
    print(f"Already done: {len(done_ids)}")
    print(f"Pending: {len(pending)}")
    print(f"output_jsonl={args.output_jsonl}")
    print(f"teacher_model={args.model}")
    print(f"fallback_model={args.fallback_model}")
    print(f"student_model_path={args.student_model_path}")
    print(f"target_topk={args.target_topk}, split_max_steps={args.split_max_steps}, max_total_steps={args.max_total_steps}")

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

    # keep one worker by default because student model scoring is GPU-heavy and API order is easier to inspect
    with ThreadPoolExecutor(max_workers=max(1, int(args.num_workers))) as ex:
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
                args.max_total_steps,
            ): item
            for item in pending
        }
        pbar = tqdm(total=len(pending), desc="Local step fix v8 bridge-safe-v5")
        for fut in as_completed(futures):
            item = futures[fut]
            sid = str(item.get("sample_id", "")).strip()
            try:
                out = fut.result()
            except Exception as e:
                q = str(item.get("question", "") or "").strip()
                cot = extract_existing_cot(item)
                out = keep_record(item, q, cot, "unexpected_error_keep_original", {"error": str(e)[:500]})
                print(f"[WARN] sample_id={sid} unexpected error -> keep: {e}")

            dbg = out.get("fix_debug", {})
            if dbg.get("changed", False):
                changed_counter += 1
            cand_counter[str(dbg.get("chosen_candidate_type", "keep"))] += 1
            reason_counter[str(dbg.get("reason", "NA"))] += 1
            base_steps_list.append(int(dbg.get("base_n_steps", 0) or 0))

            buffer.append(out)
            if len(buffer) >= args.flush_every:
                flush()

            pbar.set_postfix({
                "changed": changed_counter,
                "type": dbg.get("chosen_candidate_type", "keep"),
                "steps": f"{dbg.get('base_n_steps', 0)}->{dbg.get('final_n_steps', 0)}",
            })
            pbar.update(1)
        pbar.close()

    flush()
    total = len(pending)
    changed_ratio = changed_counter / total if total else 0.0
    print("=" * 100)
    print(f"changed={changed_counter}/{total} ({changed_ratio:.4f})")
    print("candidate_types=", dict(cand_counter))
    print("reasons=", dict(reason_counter))
    if base_steps_list:
        print(f"avg_base_steps={sum(base_steps_list) / len(base_steps_list):.2f}")
        print(f"max_base_steps={max(base_steps_list)}")
    print(f"Done. Saved to: {args.output_jsonl}")
    print("=" * 100)


if __name__ == "__main__":
    main()
