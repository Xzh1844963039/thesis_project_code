# gap_repro/fix_existing_cot_local_step_v10_gapaware_controller_v99_final_quality.py
# -*- coding: utf-8 -*-
"""
V10 final-quality local repair controller.

This version is intentionally conservative and structure-first.

Core principles:
1. Never edit LaTeX display blocks, pure equations, boxed answers, headings, or final-answer lines.
2. Only edit natural-language reasoning blocks, but actively try several editable targets.
3. Preserve original block order and all math blocks exactly.
4. Use student signals for target localization when available.
5. Use thesis-aligned scoring:
   R_i = 0.40 O_i + 0.40 D_i + 0.20 S_i
   Q   = 0.35 A + 0.35 G + 0.20 F - 0.10 C
6. Avoid low-value bridge, condition dropping, future leakage, and full-chain rewrite.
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

ALLOWED_TYPES = {
    "pedagogical_rewrite",
    "bridge_insert",
    "step_split",
    "local_clarification",
    "local_correction",
    "safe_minimal_clarification",
}

LOW_VALUE_PATTERNS = [
    r"^\s*this means\b",
    r"^\s*thus\b",
    r"^\s*therefore\b",
    r"^\s*now we\b",
    r"^\s*we can see\b",
    r"^\s*it is clear\b",
    r"^\s*clearly\b",
    r"^\s*obviously\b",
    r"^\s*so\b",
    r"^\s*from this\b",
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
# Basic text utils
# -----------------------------
def normalize_text(s: str) -> str:
    s = (s or "").replace("\r", "\n").strip()
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s


def word_count(s: str) -> int:
    return len(re.findall(r"\S+", s or ""))


def sentence_count(s: str) -> int:
    return len([x for x in re.split(r"(?<=[.!?。])\s+", s or "") if x.strip()])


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


def anchor_set(text: str) -> set:
    return set(re.findall(r"\\[A-Za-z]+|-?\d+(?:\.\d+)?|[A-Za-z]\w*|[=+\-*/^_]", text or ""))


def anchor_overlap(a: str, b: str) -> float:
    sa = anchor_set(a)
    sb = anchor_set(b)
    if not sa:
        return 0.5
    return len(sa & sb) / max(1, len(sa))


def lexical_jaccard(a: str, b: str) -> float:
    ta = set(re.findall(r"[A-Za-z0-9_\\]+", (a or "").lower()))
    tb = set(re.findall(r"[A-Za-z0-9_\\]+", (b or "").lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / max(1, len(ta | tb))


def has_boxed(text: str) -> bool:
    return bool(re.search(r"\\boxed\s*\{", text or ""))


def extract_last_boxed(text: str) -> str:
    if not text:
        return ""
    ms = re.findall(r"\\boxed\s*\{([\s\S]*?)\}", text)
    return ms[-1].strip() if ms else ""


def latex_balanced(text: str) -> bool:
    return (
        text.count("\\[") == text.count("\\]")
        and text.count("\\(") == text.count("\\)")
        and text.count("$$") % 2 == 0
    )


def is_heading(s: str) -> bool:
    t = normalize_text(s)
    return bool(
        re.fullmatch(r"#+\s+.*", t)
        or re.fullmatch(r"\d+\.\s*\*\*.*\*\*:?$", t)
        or re.fullmatch(r"\*\*.*\*\*:?$", t)
    )


def is_final_answer_like(s: str) -> bool:
    low = (s or "").lower()
    return has_boxed(s) or "final answer" in low or low.strip().startswith("answer:")


def is_display_math_only(s: str) -> bool:
    t = normalize_text(s)
    if not t:
        return False
    if "\\[" in t or "\\]" in t or "$$" in t:
        # display blocks are protected, even if they contain text-like symbols
        return True
    stripped = re.sub(r"\\[A-Za-z]+", "", t)
    stripped = re.sub(r"[0-9\s=+\-*/^_{}()[\].,<>|:;]", "", stripped)
    # If very little natural language remains and there are math anchors, treat as math-only.
    return count_math_anchors(t) >= 3 and len(stripped) <= 2


def is_editable_text_block(s: str) -> bool:
    t = normalize_text(s)
    if not t:
        return False
    if is_heading(t) or is_final_answer_like(t) or is_display_math_only(t):
        return False
    if t in {"\\[", "\\]", "$$", "$"}:
        return False
    wc = word_count(t)
    # Need enough natural language to improve. Avoid targeting one-token fragments.
    if wc < 5:
        return False
    # Pure bullet/list of numbers is not a good edit target.
    if count_math_anchors(t) >= wc and wc <= 12:
        return False
    return True


def is_weak_lead_in_block(s: str) -> bool:
    t = normalize_text(s).lower()
    if not t:
        return True
    weak_patterns = [
        r"^we will (now )?(solve|analyze|break|calculate|find|use|apply)\\b.*:?$",
        r"^to solve\\b.*steps:?$",
        r"^setting this .* gives us:?$",
        r"^starting with .*:?$",
        r"^for the .* we have:?$",
        r"^using the .*:?$",
        r"^thus,? .* can be rewritten as:?$",
        r"^therefore,? .* is:?$",
        r"^now we have .*:?$",
        r"^we set .*:?$",
        r"^rearranging gives us:?$",
        r"^substituting .*:?$",
    ]
    if any(re.search(p, t) for p in weak_patterns):
        return True
    if t.endswith(":") and count_math_anchors(t) < 2 and word_count(t) < 14:
        return True
    return False


def has_enough_local_content(s: str) -> bool:
    if not is_editable_text_block(s):
        return False
    # For non-bridge target selection, weak lead-ins are bad. But bridge target may still use
    # lead-in blocks if the next block has math. We handle that separately in bridge validation.
    wc = word_count(s)
    anchors = count_math_anchors(s)
    return anchors >= 2 or wc >= 16


def required_token_set(s: str) -> set:
    toks = set()
    toks.update(re.findall(r"\\\[[^\]]+\\\]|\\\([^\)]+\\\)", s or ""))
    toks.update(re.findall(r"\[[a-zA-Z0-9_,\s]+?\]\s*=\s*-?\d+(?:\.\d+)?", s or ""))
    toks.update(re.findall(r"[A-Za-z]\w*\s*=\s*-?\d+(?:\.\d+)?", s or ""))
    toks.update(re.findall(r"-?\d+(?:\.\d+)?", s or ""))
    return {x.strip() for x in toks if x.strip()}


def preserves_required_tokens(src: str, dst: str) -> bool:
    req = required_token_set(src)
    if not req:
        return True
    dst_norm = (dst or "").replace(" ", "")
    missed = []
    for x in req:
        if x.replace(" ", "") not in dst_norm:
            missed.append(x)
    hard_missed = [x for x in missed if "=" in x or "[" in x or "\\(" in x or "\\[" in x]
    if hard_missed:
        return False
    return len(missed) <= 1


def is_generic_bridge(s: str) -> bool:
    low = normalize_text(s).lower()
    generic = [
        r"^this allows us to",
        r"^this means",
        r"^this shows",
        r"^the next step",
        r"^we can now",
        r"^now we can",
        r"^we use this",
        r"^recall that",
        r"^it follows that",
        r"^therefore",
        r"^thus",
    ]
    return any(re.search(p, low) for p in generic)


def bridge_context_allows_insert(target: str, next_block: str) -> Tuple[bool, str]:
    """
    Bridge-guided policy:
    allow bridge when there is a plausible local transition, but keep out of exact
    list/definition/final-answer blocks.
    """
    t = normalize_text(target)
    n = normalize_text(next_block)

    if not is_editable_text_block(t):
        return False, "bridge_target_not_editable"
    if is_final_answer_like(t) or is_final_answer_like(n):
        return False, "bridge_near_final_answer"
    if is_list_or_definition_block(t):
        return False, "bridge_on_definition_or_list_target"
    if word_count(t) > 48:
        return False, "bridge_target_too_long_use_rewrite_or_split"
    if not n:
        return False, "bridge_no_next_block"

    # Allow bridge before equations, dense calculations, or structured bullet calculations.
    next_has_math = is_display_math_only(n) or ("\\[" in n or "\\]" in n or "=" in n) or count_math_anchors(n) >= 3
    target_has_math = count_math_anchors(t) >= 1
    target_is_leadin = t.endswith(":") or is_weak_lead_in_block(t)

    if target_is_leadin and next_has_math:
        return True, "ok"
    if target_has_math and next_has_math and word_count(t) <= 42:
        return True, "ok"

    return False, "bridge_no_clear_local_transition"


def bridge_is_informative(bridge: str, target: str, next_block: str) -> Tuple[bool, str]:
    """
    Bridge is accepted when it is a concise, local mathematical explanation.
    This version favors positive quality requirements over excessive blacklists.
    """
    ok_ctx, ctx_reason = bridge_context_allows_insert(target, next_block)
    if not ok_ctx:
        return False, ctx_reason

    b = normalize_text(bridge)
    if not b:
        return False, "empty_bridge"

    low = b.lower().strip()

    # Reject pure announcements, but do not ban useful relation words like "since".
    bad_starts = [
        "this allows us", "this means", "this shows", "the next step",
        "we can now", "now we can", "we use this", "recall that",
        "we will evaluate", "we will calculate", "the goal is", "we denote"
    ]
    if any(low.startswith(x) for x in bad_starts):
        return False, "generic_bridge"

    if word_count(b) < 8:
        return False, "bridge_too_short"
    if word_count(b) > 34:
        return False, "bridge_too_long"
    if "\\[" in b or "\\]" in b or "\\boxed" in b:
        return False, "bridge_contains_forbidden_latex"

    # Must be connected to local context.
    left = anchor_overlap(target, b)
    right = anchor_overlap(next_block, b) if next_block else 0.0
    if max(left, right) < 0.14 and count_math_anchors(b) < 1:
        return False, "bridge_not_connected_to_context"

    # Reject near copy of target/next.
    if lexical_jaccard(b, target) > 0.70:
        return False, "bridge_repeats_target"
    if next_block and lexical_jaccard(b, next_block) > 0.70:
        return False, "bridge_repeats_next"

    # A good bridge should contain a reasoning relation.
    relation_words = [
        "because", "since", "so that", "therefore", "requires", "condition",
        "must", "depends", "follows", "implies", "same", "opposite", "ratio",
        "domain", "positive", "negative", "before", "after", "from", "using",
        "substitute", "divide", "multiply", "simplify", "add", "subtract"
    ]
    if not any(w in low for w in relation_words) and count_math_anchors(b) < 2:
        return False, "bridge_no_reasoning_relation"

    # Do not introduce brand-new numbers not present in local target/next context.
    b_nums = set(re.findall(r"-?\d+(?:\.\d+)?", b))
    local_nums = set(re.findall(r"-?\d+(?:\.\d+)?", target + " " + next_block))
    if b_nums - local_nums:
        return False, "bridge_introduces_new_number"

    return True, "ok"


def is_list_or_definition_block(s: str) -> bool:
    t = normalize_text(s)
    low = t.lower()

    if re.match(r"^\s*[-*]\s+", t):
        return True
    if re.match(r"^\s*\d+[\).]\s+", t):
        return True
    if re.match(r"^\s*[a-zA-Z]\)\s+", t):
        return True

    definition_markers = [
        "let ", "let:", "given:", "given ", "denote", "we denote", "suppose",
        "assume", "define", "is defined as", "be the set", "be a set"
    ]
    if low.endswith(" let") or low.endswith(" let:") or low.strip() == "let:":
        return True
    if any(m in low for m in definition_markers):
        if "let" in low or "denote" in low or "given" in low or "define" in low or word_count(t) <= 32:
            return True

    if re.match(r"^\s*[-*]?\s*[A-Za-z0-9_\\\(\)\{\}\[\],\s]+:\s+.+", t) and word_count(t) <= 18:
        return True

    return False


def next_block_is_display_equation(blocks: List[str], target_idx: int) -> bool:
    if target_idx + 1 >= len(blocks):
        return False
    nxt = normalize_text(blocks[target_idx + 1])
    return is_display_math_only(nxt) or "\\[" in nxt or "\\]" in nxt or (count_math_anchors(nxt) >= 4 and "=" in nxt)


def replacement_matches_next_equation(target: str, cand_text: str, next_block: str) -> Tuple[bool, str]:
    t = normalize_text(target)
    c = normalize_text(cand_text)
    n = normalize_text(next_block)

    if not n:
        return True, "ok"
    if not (is_display_math_only(n) or "\\[" in n or "\\]" in n or "=" in n):
        return True, "ok"

    t_low = t.lower()
    c_low = c.lower()
    n_low = n.lower()

    intent_keywords = [
        ("sum", ["sum", "total"]),
        ("inequality", ["inequality"]),
        ("equation", ["equation"]),
        ("derivative", ["derivative", "differential"]),
        ("distance", ["distance"]),
        ("area", ["area"]),
        ("probability", ["probability"]),
        ("ratio", ["ratio"]),
        ("lcm", ["lcm", "least common multiple"]),
        ("logarithm", ["log", "logarithm"]),
        ("absolute", ["absolute"]),
    ]

    for _, kws in intent_keywords:
        if any(k in t_low for k in kws) and any(k in n_low for k in kws):
            if not any(k in c_low for k in kws):
                return False, "replacement_loses_equation_intent"

    risky_new_ops = ["subtract", "remove", "except", "differentiate", "integrate", "factor", "square both sides"]
    for op in risky_new_ops:
        if op in c_low and op not in t_low and op not in n_low:
            return False, "replacement_introduces_mismatched_operation"

    return True, "ok"


def is_low_value_rewrite(target: str, cand_text: str) -> bool:
    t = normalize_text(target)
    c = normalize_text(cand_text)

    if is_list_or_definition_block(t):
        return True
    if lexical_jaccard(t, c) > 0.78 and word_count(c) >= word_count(t):
        return True
    if ("options" in t.lower() or "let " in t.lower() or "denote" in t.lower()) and lexical_jaccard(t, c) > 0.45:
        return True

    return False


# -----------------------------
# Extract / protect CoT blocks
# -----------------------------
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


def split_into_blocks(text: str, max_blocks: int = 28) -> List[str]:
    """
    Structure-preserving splitter.
    - Display math blocks are atomic.
    - Headings are separate but non-editable.
    - Natural-language lines are grouped conservatively.
    """
    text = normalize_text(text)
    if not text:
        return []

    raw_lines = [x.rstrip() for x in text.split("\n") if x.strip()]
    blocks = []
    cur_text = []
    math_buf = []
    in_math = False

    def flush_text():
        nonlocal cur_text
        if cur_text:
            blocks.append(" ".join([x.strip() for x in cur_text if x.strip()]).strip())
            cur_text = []

    def flush_math():
        nonlocal math_buf
        if math_buf:
            blocks.append("\n".join(math_buf).strip())
            math_buf = []

    for line in raw_lines:
        s = line.strip()
        starts_math = ("\\[" in s) or ("$$" in s)
        ends_math = ("\\]" in s) or (s.count("$$") >= 2)

        if in_math:
            math_buf.append(s)
            if "\\]" in s or "$$" in s:
                flush_math()
                in_math = False
            continue

        if starts_math:
            flush_text()
            math_buf = [s]
            if ends_math:
                flush_math()
                in_math = False
            else:
                in_math = True
            continue

        if is_heading(s):
            flush_text()
            blocks.append(s)
            continue

        # Separate explicit numbered / bullet reasoning lines, but not one-symbol fragments.
        if re.match(r"^(\d+[.)]|[-*])\s+", s):
            flush_text()
            blocks.append(s)
            continue

        # Otherwise group adjacent natural language.
        cur_text.append(s)

    flush_text()
    if math_buf:
        flush_math()

    # If too many blocks, compress editable text blocks but keep math/final blocks protected.
    if len(blocks) <= max_blocks:
        return blocks

    compressed = []
    buffer = []
    for b in blocks:
        protected = (not is_editable_text_block(b)) or is_display_math_only(b) or is_final_answer_like(b)
        if protected:
            if buffer:
                compressed.append(" ".join(buffer).strip())
                buffer = []
            compressed.append(b)
        else:
            buffer.append(b)
            if len(buffer) >= 2:
                compressed.append(" ".join(buffer).strip())
                buffer = []
    if buffer:
        compressed.append(" ".join(buffer).strip())

    # If still too long, keep beginning and ending, but never split math blocks.
    if len(compressed) > max_blocks:
        head = compressed[: max_blocks - 5]
        tail = compressed[-5:]
        compressed = head + tail

    return [b for b in compressed if b.strip()]


def blocks_to_text(blocks: List[str]) -> str:
    return "\n".join([b.strip() for b in blocks if b.strip()]).strip()


def extract_proxy_final_answer(existing_cot: str, item: Optional[Dict[str, Any]] = None) -> str:
    if item is not None:
        extra = item.get("extra_info", {}) or {}
        for k in ["answer", "final_answer", "target", "gt_answer"]:
            if k in extra and str(extra[k]).strip():
                return str(extra[k]).strip()

    boxed = extract_last_boxed(existing_cot)
    if boxed:
        return boxed

    m = re.search(r"(Final Answer|Answer)\s*[:：]\s*([^\n\r]+)", existing_cot, flags=re.I)
    if m:
        return m.group(2).strip()

    nums = re.findall(r"(-?\d+\s*/\s*\d+|-?\d+\.\d+|-?\d+)", existing_cot)
    if nums:
        return nums[-1].strip()

    lines = [x.strip() for x in existing_cot.splitlines() if x.strip()]
    return lines[-1] if lines else ""


# -----------------------------
# Scoring helpers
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


def heuristic_score(blocks: List[str]) -> List[float]:
    out = []
    n = len(blocks)
    for i, b in enumerate(blocks):
        wc = word_count(b)
        anchors = count_math_anchors(b)
        low = b.lower()
        s = 0.0
        s += min(wc / 42.0, 1.8)
        s += min(anchors / 6.0, 1.2)
        s += 0.35 if "=" in b else 0.0
        s += 0.35 if any(x in low for x in ["therefore", "thus", "hence", "so", "it follows"]) else 0.0
        s += 0.45 if any(x in low for x in ["obviously", "clearly", "directly", "immediately"]) else 0.0
        s += 0.20 * (i / max(1, n - 1))
        if not has_enough_local_content(b):
            s -= 5.0
        out.append(s)
    return out


def analyze_student_blocks(question: str, blocks: List[str], proxy_answer: str, cons_samples: int = 0) -> Tuple[List[Dict[str, Any]], str]:
    if STUDENT is None or analyze_steps_with_student is None or not proxy_answer.strip() or len(blocks) <= 1:
        return [{} for _ in blocks], "no_student"

    try:
        with STUDENT_LOCK:
            infos = analyze_steps_with_student(
                STUDENT,
                question,
                blocks,
                proxy_answer,
                cons_samples=int(cons_samples),
            )
        if infos and len(infos) == len(blocks):
            return infos, "student_ok"
        return [{} for _ in blocks], "bad_student_infos"
    except Exception as e:
        return [{} for _ in blocks], f"student_error:{repr(e)}"


def compute_targets(question: str, blocks: List[str], proxy_answer: str, target_topk: int, cons_samples: int = 0) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    n = len(blocks)
    if n == 0:
        return [], {"reason": "empty"}

    infos, student_status = analyze_student_blocks(question, blocks, proxy_answer, cons_samples)
    heur = heuristic_score(blocks)

    O_raw = []
    D_raw = []
    S_raw = []

    for i, (b, info) in enumerate(zip(blocks, infos)):
        editable = has_enough_local_content(b)

        delta_ans_ppl = max(0.0, safe_float(info.get("delta_ans_ppl", 0.0), 0.0))
        ans_ppl = max(0.0, safe_float(info.get("ans_ppl", 0.0), 0.0))
        step_ppl = max(1.0, safe_float(info.get("step_ppl", 1.0), 1.0))
        step_entropy = max(0.0, safe_float(info.get("step_entropy", 0.0), 0.0))
        step_margin = safe_float(info.get("step_margin", 0.0), 0.0)
        jump_score = max(0.0, safe_float(info.get("jump_score", 0.0), 0.0))
        tok_len = max(1, int(safe_float(info.get("token_len", word_count(b)), 1)))

        O = 0.72 * delta_ans_ppl + 0.10 * math.log(max(1.0, ans_ppl)) + 0.18 * max(0.0, heur[i])
        D = 0.42 * math.log(max(1.0, step_ppl)) + 0.30 * step_entropy + 0.23 * jump_score - 0.12 * step_margin + 0.10 * math.log(tok_len)
        S = (
            0.40 * min(count_math_anchors(b) / 6.0, 1.5)
            + 0.25 * min(word_count(b) / 45.0, 1.4)
            + 0.20 * (1.0 if "=" in b else 0.0)
            + 0.15 * (1.0 if any(x in b.lower() for x in ["therefore", "thus", "hence", "so", "it follows"]) else 0.0)
        )

        if i == 0:
            O *= 0.70
            D *= 0.70
        if i >= n - 2 or is_final_answer_like(b):
            O *= 0.40
            D *= 0.40
            S *= 0.50
        if is_list_or_definition_block(b):
            O *= 0.35
            D *= 0.35
            S *= 0.35
        if not editable:
            O *= 0.01
            D *= 0.01
            S *= 0.01

        O_raw.append(O)
        D_raw.append(D)
        S_raw.append(S)

    O_norm = minmax(O_raw)
    D_norm = minmax(D_raw)
    S_norm = minmax(S_raw)

    targets = []
    for i, b in enumerate(blocks):
        R = 0.40 * O_norm[i] + 0.40 * D_norm[i] + 0.20 * S_norm[i]
        if not has_enough_local_content(b):
            R -= 10.0
        if i >= n - 2 or is_final_answer_like(b):
            R -= 0.40
        targets.append({
            "idx": i,
            "block_1based": i + 1,
            "R": R,
            "O": O_norm[i],
            "D": D_norm[i],
            "S": S_norm[i],
            "O_raw": O_raw[i],
            "D_raw": D_raw[i],
            "S_raw": S_raw[i],
            "editable": is_editable_text_block(b),
            "text": b,
            "student_info": infos[i],
        })

    targets = [t for t in targets if t["editable"]]
    targets.sort(key=lambda x: x["R"], reverse=True)
    return targets[:max(1, target_topk)], {
        "student_status": student_status,
        "n_blocks": n,
        "editable_blocks": sum(1 for b in blocks if is_editable_text_block(b)),
    }


# -----------------------------
# LLM candidate generation
# -----------------------------
def build_feedback(t: Dict[str, Any]) -> str:
    info = t.get("student_info", {}) or {}
    return (
        f"R={t.get('R', 0):.4f}, O={t.get('O', 0):.4f}, D={t.get('D', 0):.4f}, S={t.get('S', 0):.4f}\n"
        f"step_ppl={safe_float(info.get('step_ppl', 0.0), 0.0):.4f}, "
        f"step_entropy={safe_float(info.get('step_entropy', 0.0), 0.0):.4f}, "
        f"step_margin={safe_float(info.get('step_margin', 0.0), 0.0):.4f}, "
        f"delta_ans_ppl={safe_float(info.get('delta_ans_ppl', 0.0), 0.0):.4f}, "
        f"jump_score={safe_float(info.get('jump_score', 0.0), 0.0):.4f}"
    )


def build_prompt(question: str, blocks: List[str], target_idx: int, target: Dict[str, Any]) -> str:
    prev_ctx = "\n".join([f"Block {i+1}: {blocks[i]}" for i in range(max(0, target_idx - 2), target_idx)]) or "(empty)"
    next_ctx = "\n".join([f"Block {i+1}: {blocks[i]}" for i in range(target_idx + 1, min(len(blocks), target_idx + 3))]) or "(empty)"
    target_text = blocks[target_idx]
    feedback = build_feedback(target)

    return f"""
You are repairing ONE natural-language reasoning block in a math Chain-of-Thought.

Problem:
{question}

Previous context:
{prev_ctx}

Target block to repair:
Block {target_idx + 1}: {target_text}

Next context:
{next_ctx}

Student difficulty signal:
{feedback}

Return JSON only:
{{
  "candidates": [
    {{
      "type": "pedagogical_rewrite",
      "new_blocks": ["a clearer replacement for the target block"],
      "rationale": "short reason"
    }},
    {{
      "type": "bridge_insert",
      "new_blocks": ["one concrete mathematical bridge inserted after the target block"],
      "rationale": "short reason"
    }},
    {{
      "type": "step_split",
      "new_blocks": ["first smaller replacement block", "second smaller replacement block"],
      "rationale": "short reason"
    }},
    {{
      "type": "local_clarification",
      "new_blocks": ["a concise clarification replacement for the target block"],
      "rationale": "short reason"
    }}
  ]
}}

Hard rules:
- Only repair the target block region.
- Do NOT rewrite the whole solution.
- Do NOT output LaTeX display delimiters such as \\[ or \\].
- Do NOT output boxed final answers.
- Do NOT introduce a formula that is only justified later in the solution.
- Preserve important variables, numbers, and equations already in the target block.
- Avoid generic filler such as "This means", "Thus, we can see", "Now we".
- Each new block should be concise. Usually 1 sentence; step_split may use 2 short blocks.
""".strip()


def call_teacher(prompt: str, model: str, fallback_model: str, temperature: float, top_p: float, max_tokens: int, retries: int = 3) -> Tuple[str, str]:
    models = [model] + ([fallback_model] if fallback_model and fallback_model != model else [])
    last_err = None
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


def parse_candidates(raw: str) -> List[Dict[str, Any]]:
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

    arr = obj.get("candidates", [])
    if not isinstance(arr, list):
        return []

    out = []
    for c in arr:
        if not isinstance(c, dict):
            continue
        typ = str(c.get("type", "")).strip()
        if typ not in ALLOWED_TYPES:
            continue

        blocks = c.get("new_blocks", c.get("new_steps", []))
        if isinstance(blocks, str):
            blocks = [blocks]
        if not isinstance(blocks, list):
            continue

        cleaned = []
        for b in blocks:
            b = normalize_text(str(b))
            b = re.sub(r"^Block\s*\d+\s*[:.)]\s*", "", b, flags=re.I).strip()
            b = re.sub(r"^Step\s*\d+\s*[:.)]\s*", "", b, flags=re.I).strip()
            # Candidate itself may not contain display delimiters or boxed answers.
            if "\\[" in b or "\\]" in b or "$$" in b or "\\boxed" in b:
                continue
            # Keep one block compact.
            words = re.findall(r"\S+", b)
            if len(words) > 55:
                b = " ".join(words[:55]).strip()
            if b:
                cleaned.append(b)

        if typ == "step_split":
            cleaned = cleaned[:2]
            if len(cleaned) != 2:
                continue
        else:
            cleaned = cleaned[:1]
            if len(cleaned) != 1:
                continue

        out.append({
            "type": typ,
            "new_blocks": cleaned,
            "rationale": normalize_text(str(c.get("rationale", "")))[:220],
        })

    seen = set()
    dedup = []
    for c in out:
        key = (c["type"], " ".join(c["new_blocks"]).lower())
        if key in seen:
            continue
        seen.add(key)
        dedup.append(c)
    return dedup


def method_suitability_score(cand_type: str, target: str, next_block: str) -> float:
    """
    Method-balanced controller prior.
    This is not a hard rule; it nudges Q toward the method that fits the local issue.
    """
    t = normalize_text(target)
    n = normalize_text(next_block)
    low = t.lower()
    wc = word_count(t)
    anchors = count_math_anchors(t)

    next_math = is_display_math_only(n) or "\\[" in n or "\\]" in n or "=" in n or count_math_anchors(n) >= 3
    target_leadin = t.endswith(":") or is_weak_lead_in_block(t)
    multi_ops = sum(1 for x in [" and ", " then ", " next ", "substitute", "simplify", "solve", "rearrange", "case", "if ", "when "] if x in low)
    vague = any(x in low for x in ["clearly", "obviously", "we can see", "it is easy", "from this", "this gives", "we know that"])
    implicit = any(x in low for x in ["where", "let", "denote", "condition", "requires", "depends", "ratio", "unit", "range"]) or anchors >= 2
    possible_issue = any(x in low for x in ["incorrect", "not", "but", "however", "instead", "must be", "should be"])

    if cand_type == "bridge_insert":
        score = 0.35
        if target_leadin and next_math:
            score += 0.35
        if anchors >= 1 and next_math and wc <= 42:
            score += 0.20
        if wc > 50 or is_list_or_definition_block(t):
            score -= 0.30
        return max(0.0, min(1.0, score))

    if cand_type == "pedagogical_rewrite":
        score = 0.40
        if wc >= 18 or vague:
            score += 0.30
        if anchors >= 2:
            score += 0.10
        if is_list_or_definition_block(t):
            score -= 0.25
        return max(0.0, min(1.0, score))

    if cand_type == "step_split":
        score = 0.32
        if wc >= 24:
            score += 0.25
        if multi_ops >= 2:
            score += 0.25
        if anchors >= 3:
            score += 0.10
        if is_list_or_definition_block(t):
            score -= 0.20
        return max(0.0, min(1.0, score))

    if cand_type == "local_clarification":
        score = 0.38
        if implicit:
            score += 0.25
        if target_leadin and next_math:
            score += 0.10
        if wc <= 12 and anchors < 2:
            score -= 0.15
        return max(0.0, min(1.0, score))

    if cand_type == "local_correction":
        score = 0.25
        if possible_issue:
            score += 0.35
        if anchors >= 3:
            score += 0.10
        return max(0.0, min(1.0, score))

    if cand_type == "safe_minimal_clarification":
        score = 0.55
        if wc <= 28:
            score += 0.12
        if target_leadin or vague or implicit:
            score += 0.13
        if is_list_or_definition_block(t):
            score -= 0.35
        return max(0.0, min(1.0, score))

    return 0.5


def protected_semantic_terms(s: str) -> set:
    """
    Extract named entities / topic phrases that should not be introduced from nowhere.
    """
    t = normalize_text(s)
    terms = set()
    terms.update(re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b", t))
    terms.update(re.findall(r"\bGroup\s+[A-Z]\b", t))
    topic_phrases = [
        r"divisible by\s+\d+",
        r"end in\s+\d+",
        r"ends in\s+\d+",
        r"common difference",
        r"first term",
        r"base\s*\*\s*height",
        r"foot of the altitude",
        r"inclusion[- ]exclusion",
        r"vertex of a quadratic",
        r"quadratic function",
    ]
    for p in topic_phrases:
        for m in re.findall(p, t, flags=re.I):
            terms.add(m.lower())
    return {x.strip() for x in terms if x.strip()}


def candidate_introduces_unlocal_semantics(
    cand_text: str,
    target: str,
    next_block: str,
    prev_block: str = "",
    cand_type: str = "",
) -> Tuple[bool, str]:
    """
    Method-aware semantic safety.
    Keep hard checks for new entities/numbers, but avoid over-killing helpful
    rewrite/clarification candidates just because they introduce explanatory words.
    """
    c = normalize_text(cand_text)
    local = normalize_text(prev_block + " " + target + " " + next_block)

    cand_terms = protected_semantic_terms(c)
    local_terms_lower = {x.lower() for x in protected_semantic_terms(local)}
    new_terms = {x for x in cand_terms if x.lower() not in local_terms_lower}
    if new_terms:
        return True, "candidate_introduces_unlocal_semantic_term"

    c_nums = set(re.findall(r"-?\d+(?:\.\d+)?", c))
    local_nums = set(re.findall(r"-?\d+(?:\.\d+)?", local))
    if c_nums - local_nums:
        return True, "candidate_introduces_new_number"

    stop = {
        "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "from", "by", "with",
        "as", "is", "are", "be", "we", "can", "must", "need", "using", "since", "because",
        "so", "that", "this", "then", "therefore", "given", "find", "calculate", "determine",
        "condition", "relationship", "formula", "same", "method", "value", "values", "number",
        "result", "before", "after", "first", "next", "step", "expression", "equation",
        "function", "term", "terms", "maximum", "minimum", "solve", "rewrite", "simplify",
        "local", "quantity", "operation", "case", "cases", "equivalent", "standard",
        "explicit", "explicitly", "directly", "following", "previous", "substitute",
        "substitution", "denominator", "numerator", "ratio", "probability", "counting",
        "form", "relation", "reason", "apply", "applying", "compare", "compared"
    }
    c_words = {w.lower() for w in re.findall(r"[A-Za-z]+", c)}
    local_words = {w.lower() for w in re.findall(r"[A-Za-z]+", local)}
    new_words = {w for w in c_words - local_words if w not in stop and len(w) > 3}

    if cand_type == "bridge_insert":
        if len(new_words) >= 4:
            return True, "candidate_introduces_many_new_content_words"
    elif cand_type in {"pedagogical_rewrite", "local_clarification", "step_split", "safe_minimal_clarification"}:
        if len(new_words) >= 9 and anchor_overlap(target, c) < 0.20:
            return True, "candidate_introduces_many_new_content_words"
    else:
        if len(new_words) >= 6:
            return True, "candidate_introduces_many_new_content_words"

    return False, "ok"


def malformed_mixed_structure_target(s: str) -> bool:
    """
    Reject target blocks caused by bad splitting, e.g. prose merged with '- For circle A'.
    """
    t = normalize_text(s)
    if " - For " in t or " - Let " in t:
        return True
    if (" - " in t and word_count(t) <= 18):
        return True
    if re.search(r"\bFor circle\b|\bFor\s+[A-Z]\s*:", t):
        return True
    return False


def bridge_position_is_safe(bridge: str, target: str, next_block: str) -> Tuple[bool, str]:
    """
    Final bridge-position safety gate.
    Blocks bridges that are locally true but inserted in the wrong place.
    """
    b = normalize_text(bridge)
    t = normalize_text(target)
    n = normalize_text(next_block)
    low_t = t.lower().strip()
    low_n = n.lower().strip()

    if is_list_or_definition_block(t) or is_list_or_definition_block(n):
        return False, "bridge_position_near_definition_or_list"

    if low_t.endswith("steps:") or "follow these steps" in low_t:
        return False, "bridge_before_step_list"
    if re.match(r"^\s*\d+[\).]\s+", n) or re.match(r"^\s*[-*]\s+", n):
        return False, "bridge_before_list_item"

    formula_intro_markers = [
        " let", "let:", "recall that", "is given by", "we have:", "we know that:",
        "for any", "identity", "identities", "the formula", "as follows:"
    ]
    if any(m in low_t for m in formula_intro_markers) and (is_display_math_only(n) or "\\[" in n or "=" in n):
        if not ("sum of" in low_t and "=" not in b):
            return False, "bridge_between_intro_and_formula"

    if is_display_math_only(n) or "\\[" in n or "\\]" in n:
        if "=" in b:
            return False, "bridge_equation_before_display_equation"
        if len(re.findall(r"[A-Za-z0-9_\\]+\s*[+\-*/^]\s*[A-Za-z0-9_\\]+", b)) >= 2:
            return False, "bridge_formula_before_display_equation"

    return True, "ok"


def is_safe_minimal_target(s: str) -> bool:
    """
    A target suitable for deterministic minimal clarification.
    We avoid lists, definitions, final answers, headings, malformed split blocks,
    and generic computation lead-ins that would only become "in the next expression".
    """
    t = normalize_text(s)
    low = t.lower().strip()
    if not is_editable_text_block(t):
        return False
    if is_list_or_definition_block(t) or is_final_answer_like(t) or is_heading(t):
        return False
    if " - " in t and word_count(t) <= 20:
        return False
    if malformed_mixed_structure_target(t):
        return False
    if word_count(t) < 5:
        return False

    # These are usually already clear. Do not add low-value "in the next expression".
    generic_leadins = [
        r"^now (we )?(can )?(find|compute|calculate|simplify|analyze)\b.*:?$",
        r"^thus,? we can rewrite\b.*:?$",
        r"^continuing this process\b.*final",
        r"^substitute\b.*:?$",
    ]
    if any(re.search(p, low) for p in generic_leadins):
        return False
    return True


def safe_minimal_context_ok(target: str, next_block: str) -> Tuple[bool, str]:
    """
    Context-level safety for deterministic fallback.
    """
    t = normalize_text(target)
    n = normalize_text(next_block)
    low_t = t.lower().strip()
    low_n = n.lower().strip()

    if "\\boxed" in n or "final answer" in low_n:
        return False, "safe_minimal_before_final_answer"
    if is_list_or_definition_block(t) or is_list_or_definition_block(n):
        return False, "safe_minimal_near_definition_or_list"
    if low_t.endswith("let") or low_t.endswith("let:") or low_t.endswith("recall that") or "for any" in low_t:
        return False, "safe_minimal_formula_intro"
    return True, "ok"


def make_safe_minimal_candidate(target: str, next_block: str = "") -> Optional[Dict[str, Any]]:
    """
    Deterministic conservative fallback.
    It rewrites only common vague lead-in patterns when the change adds real method information.
    It must not degenerate into generic phrases like "in the next expression".
    """
    t = normalize_text(target)
    low = t.lower().strip()

    if not is_safe_minimal_target(t):
        return None
    ok_ctx, _ = safe_minimal_context_ok(t, next_block)
    if not ok_ctx:
        return None

    new_text = None
    rationale = ""

    # Pattern 1: "using the same method" -> ground the repeated method when local context contains it.
    if "same method" in low:
        local = (t + " " + next_block).lower()
        if "stars and bars" in local or "binom" in local or "\\binom" in t + next_block:
            new_text = re.sub(r"using the same method", "using the same stars and bars method", t, flags=re.I)
            rationale = "Clarifies the repeated counting method."
        elif "quadratic" in local:
            new_text = re.sub(r"using the same method", "using the same quadratic-solving method", t, flags=re.I)
            rationale = "Clarifies the repeated algebraic method."

    # Pattern 2: rearranged as / rewritten as before an equation.
    if new_text is None and re.search(r"\b(can be|is) (rearranged|rewritten) as:?$", low):
        if "inequality" in low or ("<" in t or ">" in t or "\\leq" in t or "\\geq" in t):
            new_text = re.sub(r"(can be|is) rearranged as:?\s*$", "can be rearranged into a standard inequality form:", t, flags=re.I)
            new_text = re.sub(r"(can be|is) rewritten as:?\s*$", "can be rewritten into an equivalent inequality form:", new_text, flags=re.I)
            rationale = "Clarifies the purpose of the rearrangement."
        else:
            new_text = re.sub(r"(can be|is) rearranged as:?\s*$", "can be rearranged into an equivalent form:", t, flags=re.I)
            new_text = re.sub(r"(can be|is) rewritten as:?\s*$", "can be rewritten into an equivalent form:", new_text, flags=re.I)
            rationale = "Clarifies that the next expression is equivalent."

    # Pattern 3: multiplying both sides by denominator.
    if new_text is None and low.startswith("multiplying both sides by"):
        if "sin" in low or "denominator" in (t + " " + next_block).lower() or "/" in next_block or "\\frac" in next_block:
            new_text = t.rstrip(":") + " eliminates the denominator:"
            rationale = "Explains why the multiplication step is used."

    # Pattern 4: common base / logarithm lead-in.
    if new_text is None and ("common base" in low or "rewriting the logarithms" in low):
        new_text = "We rewrite the logarithms using a common base so the equation can be simplified consistently."
        rationale = "Clarifies the reason for the logarithm rewrite."

    # Pattern 5: ratio / probability lead-in.
    if new_text is None and "ratio of" in low and "valid" in low and "total" in low:
        new_text = re.sub(r"can now be calculated as", "is calculated as", t, flags=re.I)
        rationale = "Makes the probability ratio statement more direct."

    # Pattern 6: cycles/remainder lead-in.
    if new_text is None and "complete cycle" in low and "remainder" in low:
        new_text = re.sub(r"Next, we need to find", "Therefore, we find", t, flags=re.I)
        rationale = "Clarifies that the next step follows from the zero cycle sum."

    if new_text is None:
        return None

    new_text = normalize_text(new_text)
    if not new_text or new_text == t:
        return None

    # Hard safety: no new numbers, no display latex, no boxed, no major length expansion.
    if "\\[" in new_text or "\\]" in new_text or "\\boxed" in new_text:
        return None
    if word_count(new_text) > max(word_count(t) + 12, int(word_count(t) * 1.45)):
        return None
    old_nums = set(re.findall(r"-?\d+(?:\.\d+)?", t + " " + next_block))
    new_nums = set(re.findall(r"-?\d+(?:\.\d+)?", new_text))
    if new_nums - old_nums:
        return None

    return {
        "type": "safe_minimal_clarification",
        "new_blocks": [new_text],
        "rationale": rationale or "Minimal safe clarification.",
        "generated_by": "deterministic_minimal_fallback",
    }




def find_retarget_indices(blocks: List[str], target_idx: int, window: int = 2) -> List[int]:
    """
    If the highest-difficulty block is protected or uninformative, try nearby reasoning blocks
    instead of immediately keeping the sample.
    """
    order = []
    for d in range(0, window + 1):
        for j in (target_idx - d, target_idx + d):
            if 0 <= j < len(blocks) and j not in order:
                order.append(j)

    good = []
    for j in order:
        b = blocks[j]
        if not is_editable_text_block(b):
            continue
        if is_final_answer_like(b) or is_heading(b) or malformed_mixed_structure_target(b):
            continue
        if is_list_or_definition_block(b):
            continue
        good.append(j)
    return good


def make_retarget_micro_candidates(target: str, next_block: str = "", prev_block: str = "") -> List[Dict[str, Any]]:
    """
    Conservative deterministic repair candidates for retargeted reasoning blocks.
    These add method information, not generic 'in the next expression' text.
    """
    t = normalize_text(target)
    n = normalize_text(next_block)
    p = normalize_text(prev_block)
    low = t.lower().strip()
    local = (p + " " + t + " " + n).lower()

    if not is_editable_text_block(t) or is_list_or_definition_block(t) or is_final_answer_like(t):
        return []

    cands: List[Dict[str, Any]] = []

    def add(typ: str, new_text: str, rationale: str):
        new_text = normalize_text(new_text)
        if not new_text or new_text == t:
            return
        if "in the next expression" in new_text.lower():
            return
        if "\\[" in new_text or "\\]" in new_text or "\\boxed" in new_text:
            return
        old_nums = set(re.findall(r"-?\d+(?:\.\d+)?", p + " " + t + " " + n))
        new_nums = set(re.findall(r"-?\d+(?:\.\d+)?", new_text))
        if new_nums - old_nums:
            return
        if word_count(new_text) > max(word_count(t) + 22, int(word_count(t) * 1.75)):
            return
        cands.append({
            "type": typ,
            "new_blocks": [new_text],
            "rationale": rationale,
            "generated_by": "deterministic_retarget_micro",
        })

    if "same method" in low:
        if "\\binom" in t + n + p or "stars and bars" in local:
            add("local_clarification", re.sub(r"same method", "same stars and bars method", t, flags=re.I), "Clarifies the repeated counting method.")
        elif "quadratic" in local:
            add("local_clarification", re.sub(r"same method", "same quadratic method", t, flags=re.I), "Clarifies the repeated algebraic method.")
        else:
            add("local_clarification", re.sub(r"same method", "same method used in the previous step", t, flags=re.I), "Clarifies the reference to the previous method.")

    if "common base" in low or "rewriting the logarithms" in low:
        add("local_clarification", "We rewrite the logarithms using a common base so both terms can be expressed through the same logarithmic quantity.", "Clarifies the purpose of changing bases.")

    if "multiplying both sides" in low and ("\\frac" in n or "/" in n or "denominator" in local):
        add("local_clarification", t.rstrip(":") + " to clear the denominator:", "Clarifies the purpose of the multiplication step.")

    if "quadratic inequality" in low and ("rearranged" in low or "standard" not in low):
        add("pedagogical_rewrite", re.sub(r"This can be rearranged as:?\s*$", "We rewrite it in standard quadratic form:", t, flags=re.I), "Clarifies the standard form used for solving.")

    if "complete cycle" in low and "remainder" in low:
        add("pedagogical_rewrite", "Since each complete cycle contributes 0, it remains to count the full cycles and the leftover terms.", "Clarifies why the cycle decomposition works.")

    if "ratio of" in low and "valid" in low and "total" in low:
        add("local_clarification", re.sub(r"can now be calculated as", "is calculated as", t, flags=re.I), "Makes the probability ratio statement direct.")

    if "divisible by" in low and "sum" in low:
        add("bridge_insert", "The relevant condition is that the digit sum must be a multiple of the divisor.", "Clarifies the divisibility condition.")

    if word_count(t) >= 26 and (". " in t or "; " in t):
        parts = re.split(r"(?<=[.;])\s+", t, maxsplit=1)
        if len(parts) == 2 and all(word_count(x) >= 5 for x in parts):
            cands.append({
                "type": "step_split",
                "new_blocks": [parts[0].strip(), parts[1].strip()],
                "rationale": "Splits a long reasoning block into two shorter steps.",
                "generated_by": "deterministic_retarget_micro",
            })

    if any(x in low for x in ["we can see", "clearly", "obviously", "it follows"]):
        add("pedagogical_rewrite", re.sub(r"\b(clearly|obviously)\b", "from the previous relation", t, flags=re.I), "Replaces vague reasoning language with a grounded reference.")

    out = []
    seen = set()
    for c in cands:
        key = (c["type"], " ".join(c["new_blocks"]).lower())
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def make_active_repair_candidates(target: str, next_block: str = "", prev_block: str = "") -> List[Dict[str, Any]]:
    """
    Broader deterministic fallback candidate pool.
    Unlike make_safe_minimal_candidate(), this creates several conservative alternatives
    for common mathematical lead-in / explanation blocks, then validate_candidate decides.
    """
    t = normalize_text(target)
    n = normalize_text(next_block)
    p = normalize_text(prev_block)
    low = t.lower().strip()
    local = (p + " " + t + " " + n).lower()

    if not is_safe_minimal_target(t):
        return []

    cands: List[Dict[str, Any]] = []

    def add(typ: str, new_text: str, rationale: str):
        new_text = normalize_text(new_text)
        if not new_text or new_text == t:
            return
        if "\\[" in new_text or "\\]" in new_text or "\\boxed" in new_text:
            return
        if word_count(new_text) > max(word_count(t) + 18, int(word_count(t) * 1.60)):
            return
        # Do not introduce new numbers.
        old_nums = set(re.findall(r"-?\d+(?:\.\d+)?", t + " " + n + " " + p))
        new_nums = set(re.findall(r"-?\d+(?:\.\d+)?", new_text))
        if new_nums - old_nums:
            return
        cands.append({
            "type": typ,
            "new_blocks": [new_text],
            "rationale": rationale,
            "generated_by": "deterministic_active_repair",
        })

    # 1) Formula lead-in before equation: make purpose explicit but do not write equation.
    next_has_equation = is_display_math_only(n) or "\\[" in n or "=" in n or count_math_anchors(n) >= 4
    if next_has_equation:
        if low.endswith(":"):
            if "sum" in low:
                add("safe_minimal_clarification", t.rstrip(":") + " explicitly:", "Clarifies that the following formula computes the stated sum.")
            elif "probability" in low or "ratio" in low:
                add("safe_minimal_clarification", t.rstrip(":") + " using the following ratio:", "Clarifies that the next formula is the probability ratio.")
            elif "derivative" in low:
                add("safe_minimal_clarification", t.rstrip(":") + " by applying the derivative rule:", "Clarifies the derivative rule application.")
            elif "log" in low or "logarithm" in low:
                add("safe_minimal_clarification", t.rstrip(":") + " using the change-of-base relation:", "Clarifies the logarithm conversion.")
            elif "rearranged" in low or "rewritten" in low:
                add("safe_minimal_clarification", t.rstrip(":") + " into the equivalent form below:", "Clarifies the equivalence of the next expression.")
            elif "multiplying both sides" in low:
                add("safe_minimal_clarification", t.rstrip(":") + " to clear the denominator:", "Clarifies why both sides are multiplied.")
            elif ("calculate" in low or "compute" in low) and ("ratio" in low or "probability" in low or "sum" in low):
                add("safe_minimal_clarification", t.rstrip(":") + " using the formula below:", "Clarifies the role of the following formula.")

    # 2) Replace vague references such as "same method", "this", "it".
    if "same method" in low:
        if "\\binom" in t + n + p or "stars and bars" in local:
            add("local_clarification", re.sub(r"same method", "same stars and bars method", t, flags=re.I), "Names the repeated counting method.")
        elif "quadratic" in local:
            add("local_clarification", re.sub(r"same method", "same quadratic-solving method", t, flags=re.I), "Names the repeated algebraic method.")
        else:
            add("local_clarification", re.sub(r"same method", "same method as in the previous step", t, flags=re.I), "Makes the reference to the previous method explicit.")

    if ("this gives" in low or "this yields" in low or "we get" in low) and next_has_equation:
        add("pedagogical_rewrite", re.sub(r"\bThis (gives|yields)\b", "This leads to", t, flags=re.I), "Uses a clearer transition into the next expression.")

    # 3) Common purpose clarifications.
    if "divisible by" in low and "sum of" in low:
        add("bridge_insert", "The relevant condition is that this sum must be a multiple of the divisor.", "Clarifies the divisibility condition without adding a new formula.")

    if "absolute values" in low and "nonincreasing" in low:
        add("pedagogical_rewrite", "To keep the absolute values nonincreasing, we should organize the sequence by absolute value before choosing signs.", "Clarifies the ordering strategy.")

    if "common base" in low or "rewriting the logarithms" in low:
        add("local_clarification", "We rewrite the logarithms using a common base so the two terms can be compared in the same variable.", "Clarifies the purpose of the logarithm rewrite.")

    if "quadratic inequality" in low and ("rearranged" in low or "standard" not in low):
        add("pedagogical_rewrite", re.sub(r"This can be rearranged as:?\s*$", "We rewrite it in standard quadratic form:", t, flags=re.I), "Clarifies the standard quadratic form.")

    if "complete cycle" in low and "remainder" in low:
        add("pedagogical_rewrite", "Since each complete cycle contributes 0, only the number of full cycles and the remaining terms affect the total sum.", "Clarifies why the cycle count matters.")

    if "ratio of" in low and "valid" in low and "total" in low:
        add("local_clarification", re.sub(r"can now be calculated as", "is calculated as", t, flags=re.I), "Makes the probability ratio statement more direct.")

    if "multiplying both sides by" in low and ("denominator" in local or "\\frac" in n or "/" in n):
        add("local_clarification", t.rstrip(":") + " to eliminate the denominator:", "Clarifies why this multiplication is valid.")

    # 4) If target is long and has multiple clauses, try a safe split of the same text.
    if word_count(t) >= 24 and (". " in t or "; " in t):
        parts = re.split(r"(?<=[.;])\s+", t, maxsplit=1)
        if len(parts) == 2 and all(word_count(x) >= 5 for x in parts):
            cands.append({
                "type": "step_split",
                "new_blocks": [parts[0].strip(), parts[1].strip()],
                "rationale": "Splits a long reasoning block into two shorter steps without changing content.",
                "generated_by": "deterministic_active_repair",
            })

    # Dedup
    out = []
    seen = set()
    for c in cands:
        key = (c["type"], " ".join(c["new_blocks"]).lower())
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def safe_minimal_is_valid(base_blocks: List[str], target_idx: int, cand: Dict[str, Any], edited_blocks: List[str]) -> Tuple[bool, str]:
    """
    Extra conservative validation for deterministic fallback.
    """
    target = base_blocks[target_idx]
    new_text = " ".join(cand.get("new_blocks", []))
    next_block = base_blocks[target_idx + 1] if target_idx + 1 < len(base_blocks) else ""
    prev_block = base_blocks[target_idx - 1] if target_idx - 1 >= 0 else ""

    if cand.get("type") != "safe_minimal_clarification":
        return False, "not_safe_minimal"
    if not is_safe_minimal_target(target):
        return False, "bad_safe_minimal_target"
    ok_ctx, ctx_reason = safe_minimal_context_ok(target, next_block)
    if not ok_ctx:
        return False, ctx_reason
    if "in the next expression" in new_text.lower():
        return False, "safe_minimal_generic_next_expression"
    if is_list_or_definition_block(target):
        return False, "safe_minimal_definition_or_list"
    if not preserves_required_tokens(target, new_text):
        return False, "safe_minimal_lost_required_tokens"
    unlocal, reason = candidate_introduces_unlocal_semantics(new_text, target, next_block, prev_block, cand.get("type", ""))
    if unlocal:
        return False, reason
    if lexical_jaccard(target, new_text) < 0.25:
        return False, "safe_minimal_too_different"
    if word_count(new_text) > max(word_count(target) + 12, int(word_count(target) * 1.45)):
        return False, "safe_minimal_too_long"
    return True, "ok"


def is_quality_rescue_candidate(cand: Dict[str, Any], target: str, cand_text: str, next_block: str, qmeta: Dict[str, Any]) -> Tuple[bool, str]:
    """
    A final active rescue gate for teacher-generated candidates.
    It allows a candidate that is structurally safe but missed the main/backup thresholds,
    as long as it has clear local pedagogical value.
    This is stricter for bridge and looser for rewrite/clarification/split.
    """
    typ = cand.get("type", "")
    t = normalize_text(target)
    c = normalize_text(cand_text)
    n = normalize_text(next_block)

    if not c or typ == "keep":
        return False, "empty_or_keep"
    if is_list_or_definition_block(t) or is_final_answer_like(t) or is_heading(t):
        return False, "rescue_bad_target"
    if "\\boxed" in c or "\\[" in c or "\\]" in c:
        return False, "rescue_contains_forbidden_latex"
    if "in the next expression" in c.lower():
        return False, "rescue_generic_next_expression"

    A = qmeta["Q_terms"]["A_answer_recoverability"]
    F = qmeta["Q_terms"]["F_structural_fidelity"]
    C = qmeta["Q_terms"]["C_edit_cost"]
    Q = qmeta["Q_terms"]["Q"]
    suitability = qmeta.get("method_suitability", 0.5)

    # Common hard floor.
    if A < 0.34 or F < 0.34 or C > 1.04 or Q < 0.10 or suitability < 0.30:
        return False, "rescue_score_floor"

    # Bridge rescue is risky; only allow if it is strongly positioned and relation-bearing.
    if typ == "bridge_insert":
        if suitability < 0.65 or A < 0.45 or F < 0.45 or C > 0.90:
            return False, "rescue_bridge_score_floor"
        ok_pos, pos_reason = bridge_position_is_safe(c, t, n) if "bridge_position_is_safe" in globals() else (True, "ok")
        if not ok_pos:
            return False, pos_reason
        # It should not precompute the next formula.
        if (is_display_math_only(n) or "\\[" in n or "\\]" in n) and "=" in c:
            return False, "rescue_bridge_precomputes_formula"
        return True, "ok_bridge_rescue"

    # Non-bridge candidates may be accepted if they make a real clarification.
    if typ in {"pedagogical_rewrite", "local_clarification", "step_split", "local_correction", "safe_minimal_clarification"}:
        # Reject near-identical longer fluff.
        if lexical_jaccard(t, c) > 0.86 and word_count(c) >= word_count(t):
            return False, "rescue_low_value_near_copy"
        # Require some local overlap but not total replacement.
        if anchor_overlap(t, c) < 0.10 and count_math_anchors(t) >= 1:
            return False, "rescue_insufficient_local_overlap"
        # Avoid excessive expansion.
        if word_count(c) > max(word_count(t) + 28, int(word_count(t) * 1.85)):
            return False, "rescue_too_long"
        return True, "ok_nonbridge_rescue"

    return False, "unknown_type"


def candidate_has_bad_method_label(cand_text: str, target: str, next_block: str, prev_block: str = "") -> Tuple[bool, str]:
    c = normalize_text(cand_text).lower()
    local = normalize_text(prev_block + " " + target + " " + next_block).lower()

    method_labels = {
        "change_of_base": ["change-of-base", "change of base"],
        "taylor": ["taylor"],
        "quadratic_formula": ["quadratic formula"],
        "stars_and_bars": ["stars and bars"],
        "inclusion_exclusion": ["inclusion-exclusion", "inclusion exclusion"],
        "chain_rule": ["chain rule"],
    }

    for key, labels in method_labels.items():
        if any(x in c for x in labels) and not any(x in local for x in labels):
            if key == "change_of_base" and ("log_" in local or "log_{" in local or "common base" in local):
                continue
            return True, f"unsupported_method_label_{key}"

    return False, "ok"


def candidate_repeats_adjacent_formula(cand_text: str, target: str, next_block: str, prev_block: str = "") -> Tuple[bool, str]:
    c = normalize_text(cand_text)
    local_prev_next = normalize_text(prev_block + " " + next_block)

    cand_math = re.findall(r"\\\([^)]{4,}\\\)|[A-Za-z_]+\s*=\s*[^,.]+|\\frac\{[^}]+\}\{[^}]+\}", c)
    local_math = re.findall(r"\\\([^)]{4,}\\\)|[A-Za-z_]+\s*=\s*[^,.]+|\\frac\{[^}]+\}\{[^}]+\}", local_prev_next)

    cand_norm = {normalize_text(x).lower() for x in cand_math}
    local_norm = {normalize_text(x).lower() for x in local_math}

    if cand_norm and len(cand_norm & local_norm) >= 1 and word_count(c) <= 28:
        return True, "candidate_repeats_adjacent_formula"

    if "\\delta a" in c.lower() and "\\delta a" in local_prev_next.lower():
        return True, "candidate_repeats_adjacent_formula"

    return False, "ok"


def candidate_misaligns_next_formula(cand_text: str, target: str, next_block: str) -> Tuple[bool, str]:
    c = normalize_text(cand_text).lower()
    t = normalize_text(target).lower()
    n = normalize_text(next_block).lower()

    if "equating the two ratios" in c or "equate the two ratios" in c:
        if "from the first ratio" in t or "from the second ratio" in n or re.search(r"r\s*=", n):
            return True, "candidate_misaligns_ratio_step"

    if "from the first ratio" in t and "first ratio" not in c and ("equat" in c or "two ratios" in c):
        return True, "candidate_loses_ratio_specificity"

    if ("log_2" in t or "log_{2}" in t or "log_{2}" in n) and ("implies" in t or "< 2^" in n):
        if "change-of-base" in c or "change of base" in c:
            return True, "candidate_wrong_log_method_label"

    return False, "ok"


def candidate_has_bad_discourse_transition(cand_text: str, target: str, next_block: str, following_block: str = "") -> Tuple[bool, str]:
    c = normalize_text(cand_text).lower()
    f = normalize_text(following_block).lower()
    n = normalize_text(next_block).lower()

    if "for the same reason as above" in f:
        if "same reason" not in c and "similarly" not in c and "also" not in c:
            return True, "candidate_breaks_same_reason_context"

    if ("final answer" in n or "\\boxed" in n) and ("we found" in c or "total" in c or "valid combinations" in c):
        return True, "candidate_bridge_too_close_to_final"

    return False, "ok"



def candidate_is_low_value_paraphrase(cand: Dict[str, Any], cand_text: str, target: str, next_block: str = "", prev_block: str = "") -> Tuple[bool, str]:
    """
    Reject edits that mostly paraphrase an already clear sentence without adding concrete
    mathematical/method information.
    """
    typ = cand.get("type", "")
    c = normalize_text(cand_text)
    t = normalize_text(target)
    low_c = c.lower()
    low_t = t.lower()

    if typ in {"bridge_insert", "step_split"}:
        return False, "ok"

    generic_phrases = [
        "we can set up the equations",
        "we will use",
        "we need to analyze",
        "we need to understand",
        "we cannot use this value",
        "is calculated to be",
        "we can express",
        "we can rewrite",
    ]

    jac = lexical_jaccard(t, c)
    target_anchors = count_math_anchors(t)
    cand_anchors = count_math_anchors(c)

    method_terms = [
        "powers of 2", "total time", "total distance", "single fraction",
        "common denominator", "critical points", "complementary counting",
        "cycle", "remainder", "denominator", "digit", "parity",
        "intersection points", "same parity", "semicircles", "complex plane",
        "clear the denominator", "standard quadratic", "ratio", "probability"
    ]
    adds_method_term = any(term in low_c and term not in low_t for term in method_terms)

    if jac >= 0.62 and not adds_method_term and cand_anchors <= target_anchors + 1:
        if any(p in low_c for p in generic_phrases) or abs(word_count(c) - word_count(t)) <= 8:
            return True, "low_value_paraphrase"

    clear_case_markers = ["not a prime", "discard this case", "valid solution", "final answer", "minimum price"]
    if any(m in low_t for m in clear_case_markers) and jac >= 0.45 and not adds_method_term:
        return True, "low_value_case_or_answer_paraphrase"

    return False, "ok"


def candidate_is_too_close_to_final_region(cand: Dict[str, Any], base_blocks: List[str], target_idx: int, cand_text: str) -> Tuple[bool, str]:
    """
    Reject low-value edits very close to final answer. Near the end, only keep edits that
    clarify a concrete computation, not summary/final wording.
    """
    target = normalize_text(base_blocks[target_idx])
    c = normalize_text(cand_text)
    low_t = target.lower()
    low_c = c.lower()

    tail = normalize_text("\n".join(base_blocks[target_idx: min(len(base_blocks), target_idx + 4)])).lower()
    near_final = ("\\boxed" in tail) or ("final answer" in tail) or ("thus, the final" in tail)
    if not near_final:
        return False, "ok"

    concrete_ok_terms = [
        "sum of the digits", "clear the denominator", "multiply", "substitute",
        "remainder", "mod", "total number", "add", "subtract", "simplifies to"
    ]
    concrete = any(term in low_c for term in concrete_ok_terms)

    bad_final_terms = [
        "final answer", "minimum price", "total number", "valid combinations",
        "is calculated by", "meets the revenue", "we have found",
        "corresponds to a unique", "count the solutions"
    ]

    if any(term in low_t for term in bad_final_terms) or any(term in low_c for term in bad_final_terms):
        if not concrete:
            return True, "low_value_final_near_edit"

    low_value, _ = candidate_is_low_value_paraphrase(cand, c, target)
    if low_value and not concrete:
        return True, "low_value_final_near_paraphrase"

    return False, "ok"

def final_quality_postfilter(
    cand: Dict[str, Any],
    base_blocks: List[str],
    target_idx: int,
    cand_text: str,
) -> Tuple[bool, str]:
    target = base_blocks[target_idx]
    prev_block = base_blocks[target_idx - 1] if target_idx - 1 >= 0 else ""
    next_block = base_blocks[target_idx + 1] if target_idx + 1 < len(base_blocks) else ""
    following_block = base_blocks[target_idx + 2] if target_idx + 2 < len(base_blocks) else ""

    for fn in (candidate_has_bad_method_label, candidate_repeats_adjacent_formula):
        bad, reason = fn(cand_text, target, next_block, prev_block)
        if bad:
            return False, reason

    bad, reason = candidate_misaligns_next_formula(cand_text, target, next_block)
    if bad:
        return False, reason

    bad, reason = candidate_has_bad_discourse_transition(cand_text, target, next_block, following_block)
    if bad:
        return False, reason

    bad, reason = candidate_is_low_value_paraphrase(cand, cand_text, target, next_block, prev_block)
    if bad:
        return False, reason

    bad, reason = candidate_is_too_close_to_final_region(cand, base_blocks, target_idx, cand_text)
    if bad:
        return False, reason

    return True, "ok"


# -----------------------------
# Candidate validation and scoring
# -----------------------------
def is_low_value_candidate(cand_text: str, target_text: str) -> bool:
    low = cand_text.lower().strip()
    if any(re.search(p, low) for p in LOW_VALUE_PATTERNS):
        # If it starts generic and adds no new math anchor, reject.
        if anchor_overlap(target_text, cand_text) < 0.45:
            return True
    if word_count(cand_text) < 5 and count_math_anchors(cand_text) == 0:
        return True
    if lexical_jaccard(cand_text, target_text) > 0.92:
        return True
    return False


def apply_candidate(blocks: List[str], target_idx: int, cand: Dict[str, Any], max_total_blocks: int) -> List[str]:
    typ = cand["type"]
    new_blocks = [normalize_text(x) for x in cand["new_blocks"] if normalize_text(x)]

    if typ == "bridge_insert":
        out = blocks[:target_idx + 1] + new_blocks[:1] + blocks[target_idx + 1:]
    else:
        out = blocks[:target_idx] + new_blocks + blocks[target_idx + 1:]

    if len(out) > max_total_blocks:
        return blocks[:]
    return out


def validate_candidate(base_blocks: List[str], target_idx: int, cand: Dict[str, Any], edited_blocks: List[str], max_total_blocks: int) -> Tuple[bool, str]:
    if target_idx < 0 or target_idx >= len(base_blocks):
        return False, "bad_target_idx"
    target = base_blocks[target_idx]
    if not has_enough_local_content(target):
        return False, "target_not_informative_enough"
    if not cand.get("new_blocks"):
        return False, "empty_candidate"
    if cand["type"] not in ALLOWED_TYPES:
        return False, "bad_type"

    cand_text = " ".join(cand["new_blocks"])
    base_text = blocks_to_text(base_blocks)
    edited_text = blocks_to_text(edited_blocks)

    if edited_text == base_text:
        return False, "unchanged"
    if len(edited_blocks) > max_total_blocks:
        return False, "too_many_blocks"
    if "\\[" in cand_text or "\\]" in cand_text or "$$" in cand_text:
        return False, "candidate_contains_display_delimiter"
    if "\\boxed" in cand_text:
        return False, "candidate_contains_boxed"
    if is_low_value_candidate(cand_text, target):
        return False, "low_value_candidate"

    next_block = base_blocks[target_idx + 1] if target_idx + 1 < len(base_blocks) else ""
    prev_block = base_blocks[target_idx - 1] if target_idx - 1 >= 0 else ""

    unlocal, unlocal_reason = candidate_introduces_unlocal_semantics(cand_text, target, next_block, prev_block, cand.get("type", ""))
    if unlocal:
        return False, unlocal_reason

    if "in the next expression" in cand_text.lower():
        return False, "generic_next_expression_candidate"

    if malformed_mixed_structure_target(target):
        return False, "malformed_mixed_structure_target"

    ok_final_pf, final_pf_reason = final_quality_postfilter(cand, base_blocks, target_idx, cand_text)
    if not ok_final_pf:
        return False, final_pf_reason

    if cand["type"] == "bridge_insert":
        ok_bridge, bridge_reason = bridge_is_informative(cand_text, target, next_block)
        if not ok_bridge:
            return False, bridge_reason
        ok_pos, pos_reason = bridge_position_is_safe(cand_text, target, next_block)
        if not ok_pos:
            return False, pos_reason
    else:
        if is_weak_lead_in_block(target):
            return False, "weak_leadin_rewrite_target"
        if is_list_or_definition_block(target):
            return False, "protected_list_or_definition_target"
        if is_low_value_rewrite(target, cand_text):
            return False, "low_value_rewrite"
        if not preserves_required_tokens(target, cand_text):
            return False, "lost_required_tokens"
        if next_block_is_display_equation(base_blocks, target_idx):
            ok_match, match_reason = replacement_matches_next_equation(target, cand_text, next_block)
            if not ok_match:
                return False, match_reason
        if cand["type"] == "safe_minimal_clarification":
            ok_min, min_reason = safe_minimal_is_valid(base_blocks, target_idx, cand, edited_blocks)
            if not ok_min:
                return False, min_reason

    base_words = word_count(base_text)
    edited_words = word_count(edited_text)
    if edited_words > max(base_words + 65, int(base_words * 1.18)):
        return False, "global_too_long"

    if word_count(cand_text) > 80:
        return False, "candidate_too_long"
    if cand["type"] != "step_split" and len(cand["new_blocks"]) != 1:
        return False, "wrong_block_count"
    if cand["type"] == "step_split" and len(cand["new_blocks"]) != 2:
        return False, "wrong_split_count"

    # Preserve global structure exactly for display math and boxed answer.
    if base_text.count("\\[") != edited_text.count("\\[") or base_text.count("\\]") != edited_text.count("\\]"):
        return False, "changed_latex_delimiter_count"
    if not latex_balanced(edited_text):
        return False, "latex_unbalanced"
    if has_boxed(base_text):
        if not has_boxed(edited_text):
            return False, "lost_boxed"
        if extract_last_boxed(base_text) != extract_last_boxed(edited_text):
            return False, "changed_boxed_answer"

    # If target has real math anchors, replacement/split must preserve enough of them.
    target_anchor = count_math_anchors(target)
    if cand["type"] != "bridge_insert" and target_anchor >= 3:
        if anchor_overlap(target, cand_text) < 0.38:
            return False, "lost_target_anchors"

    # Avoid bridge that just repeats next block.
    if cand["type"] == "bridge_insert" and target_idx + 1 < len(base_blocks):
        if lexical_jaccard(cand_text, base_blocks[target_idx + 1]) > 0.72:
            return False, "copies_next_block"

    return True, "ok"


def score_answer_ppl(question: str, reasoning: str, answer: str) -> Optional[float]:
    if STUDENT is None or not answer.strip():
        return None
    try:
        with STUDENT_LOCK:
            out = STUDENT.score_answer(question, reasoning, answer)
        if isinstance(out, dict):
            for k in ["ppl", "ans_ppl", "answer_ppl", "loss", "ans_loss"]:
                if k in out:
                    return safe_float(out[k], None)
        return safe_float(out, None)
    except Exception:
        return None


def local_difficulty(question: str, blocks: List[str], proxy_answer: str, idx: int) -> Optional[float]:
    if STUDENT is None or analyze_steps_with_student is None or not proxy_answer.strip():
        return None
    try:
        with STUDENT_LOCK:
            infos = analyze_steps_with_student(STUDENT, question, blocks, proxy_answer, cons_samples=0)
        if not infos:
            return None
        idx = max(0, min(idx, len(infos) - 1))
        info = infos[idx]
        return (
            0.48 * math.log(max(1.0, safe_float(info.get("step_ppl", 1.0), 1.0)))
            + 0.30 * safe_float(info.get("step_entropy", 0.0), 0.0)
            + 0.22 * safe_float(info.get("jump_score", 0.0), 0.0)
            - 0.10 * safe_float(info.get("step_margin", 0.0), 0.0)
        )
    except Exception:
        return None


def score_candidate(
    question: str,
    base_blocks: List[str],
    edited_blocks: List[str],
    target_idx: int,
    cand: Dict[str, Any],
    proxy_answer: str,
    base_ans_ppl: Optional[float],
    base_local_diff: Optional[float],
) -> Tuple[float, Dict[str, Any]]:
    base_text = blocks_to_text(base_blocks)
    edited_text = blocks_to_text(edited_blocks)
    target_text = base_blocks[target_idx]
    cand_text = " ".join(cand["new_blocks"])

    # A: answer recoverability
    edited_ans_ppl = score_answer_ppl(question, edited_text, proxy_answer)
    if base_ans_ppl is not None and edited_ans_ppl is not None:
        rel = (edited_ans_ppl - base_ans_ppl) / max(1e-6, abs(base_ans_ppl))
        A = max(0.0, min(1.0, 1.0 - max(0.0, rel) / 0.16))
    else:
        A = 1.0 if ((not has_boxed(base_text)) or extract_last_boxed(base_text) == extract_last_boxed(edited_text)) else 0.0

    # G: learnability gain
    edited_local_diff = local_difficulty(question, edited_blocks, proxy_answer, min(target_idx, len(edited_blocks) - 1))
    if base_local_diff is not None and edited_local_diff is not None:
        gain = (base_local_diff - edited_local_diff) / max(1.0, abs(base_local_diff))
        G = max(0.0, min(1.0, 0.52 + 1.8 * gain))
    else:
        prior = {
            "pedagogical_rewrite": 0.58,
            "bridge_insert": 0.56,
            "step_split": 0.60,
            "local_clarification": 0.59,
            "local_correction": 0.55,
            "safe_minimal_clarification": 0.66,
        }.get(cand["type"], 0.55)
        density_bonus = min((word_count(target_text) + count_math_anchors(target_text)) / 70.0, 0.18)
        G = max(0.0, min(1.0, prior + density_bonus))

    # F: structural fidelity
    global_anchor_ratio = min(1.0, count_math_anchors(edited_text) / max(1.0, count_math_anchors(base_text)))
    if cand["type"] == "bridge_insert":
        next_text = base_blocks[target_idx + 1] if target_idx + 1 < len(base_blocks) else ""
        local_preserve = max(anchor_overlap(target_text, cand_text), anchor_overlap(next_text, cand_text))
    else:
        local_preserve = anchor_overlap(target_text, cand_text)
    boxed_preserve = 1.0 if ((not has_boxed(base_text)) or extract_last_boxed(base_text) == extract_last_boxed(edited_text)) else 0.0
    delimiter_preserve = 1.0 if (base_text.count("\\[") == edited_text.count("\\[") and base_text.count("\\]") == edited_text.count("\\]")) else 0.0
    F = max(0.0, min(1.0, 0.35 * global_anchor_ratio + 0.30 * local_preserve + 0.20 * boxed_preserve + 0.15 * delimiter_preserve))

    # C: edit cost
    word_growth = max(0.0, (word_count(edited_text) - word_count(base_text)) / max(1.0, word_count(base_text)))
    block_growth = max(0.0, (len(edited_blocks) - len(base_blocks)) / max(1.0, len(base_blocks)))
    disruption = 1.0 - lexical_jaccard(target_text, cand_text)
    if cand["type"] == "bridge_insert":
        disruption *= 0.65
    C = max(0.0, min(1.0, 0.42 * word_growth / 0.14 + 0.23 * block_growth / 0.18 + 0.35 * disruption))

    Q = 0.35 * A + 0.35 * G + 0.20 * F - 0.10 * C

    # Balanced repair preference:
    # bridge is useful but high-risk; rewrite/split/clarification are safer when they pass fidelity checks.
    suitability = method_suitability_score(cand["type"], target_text, base_blocks[target_idx + 1] if target_idx + 1 < len(base_blocks) else "")
    Q += 0.08 * (suitability - 0.50)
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
        "local_anchor_overlap": local_preserve,
        "word_growth": word_growth,
        "block_growth": block_growth,
        "method_suitability": method_suitability_score(cand["type"], target_text, base_blocks[target_idx + 1] if target_idx + 1 < len(base_blocks) else ""),
    }


# -----------------------------
# Process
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


def process_one(item: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    question = str(item.get("question", "")).strip()
    existing_cot = extract_existing_cot(item)
    if not question or not existing_cot:
        raise ValueError("missing question or existing cot")

    base_blocks = split_into_blocks(existing_cot, max_blocks=args.split_max_blocks)
    base_text = blocks_to_text(base_blocks)
    proxy_answer = extract_proxy_final_answer(existing_cot, item)

    targets, target_meta = compute_targets(
        question,
        base_blocks,
        proxy_answer,
        target_topk=args.target_topk,
        cons_samples=args.cons_samples,
    )

    if not targets:
        return build_train_record(item, base_text, {
            "version": "v10_gapaware_controller_v99_final_quality",
            "changed": False,
            "reason": "no_editable_target",
            "base_n_blocks": len(base_blocks),
            "target_meta": target_meta,
        })

    teacher_candidate_count = 0
    main_valid_count = 0
    backup_valid_count = 0
    eval_infos = []
    valid = []
    fallback_valid = []
    rescue_valid = []

    base_ans_ppl = score_answer_ppl(question, base_text, proxy_answer)

    for target in targets:
        target_idx = int(target["idx"])
        prompt = build_prompt(question, base_blocks, target_idx, target)
        raw, actual_model = call_teacher(
            prompt,
            args.model,
            args.fallback_model,
            args.temperature,
            args.top_p,
            args.max_tokens,
            retries=3,
        )
        cands = parse_candidates(raw)
        teacher_candidate_count += len(cands)
        base_local_diff = local_difficulty(question, base_blocks, proxy_answer, target_idx)

        eval_infos.append({
            "target_idx": target_idx,
            "target_1based": target_idx + 1,
            "target_R": target.get("R"),
            "teacher_model": actual_model,
            "parsed_candidate_count": len(cands),
            "raw_preview": raw[:300],
        })

        for cand in cands:
            edited_blocks = apply_candidate(base_blocks, target_idx, cand, args.max_total_blocks)
            ok, pre_reason = validate_candidate(base_blocks, target_idx, cand, edited_blocks, args.max_total_blocks)

            info = {
                "target_idx": target_idx,
                "target_1based": target_idx + 1,
                "cand_type": cand.get("type"),
                "cand_blocks": cand.get("new_blocks", []),
                "prefilter_pass": ok,
                "prefilter_reason": pre_reason,
                "rationale": cand.get("rationale", ""),
            }

            if not ok:
                eval_infos.append(info)
                continue

            Q, qmeta = score_candidate(
                question,
                base_blocks,
                edited_blocks,
                target_idx,
                cand,
                proxy_answer,
                base_ans_ppl,
                base_local_diff,
            )
            info.update(qmeta)
            info["Q"] = Q

            A = qmeta["Q_terms"]["A_answer_recoverability"]
            F = qmeta["Q_terms"]["F_structural_fidelity"]
            C = qmeta["Q_terms"]["C_edit_cost"]

            suitability = qmeta.get("method_suitability", 0.5)
            strong = Q >= args.min_q and A >= args.min_A and F >= args.min_F and C <= args.max_C and suitability >= args.min_method_suitability
            backup = Q >= args.backup_min_q and A >= args.backup_min_A and F >= args.backup_min_F and C <= args.backup_max_C and suitability >= args.backup_min_method_suitability
            info["strong_pass"] = strong
            info["backup_pass"] = backup
            eval_infos.append(info)

            if strong:
                main_valid_count += 1
                valid.append(("main", Q, cand, edited_blocks, qmeta, target_idx))
            elif backup:
                backup_valid_count += 1
                valid.append(("backup", Q, cand, edited_blocks, qmeta, target_idx))
            else:
                # Method-balanced fallback: if a candidate is structurally valid, locally suitable,
                # and not too costly, keep it as a rescue instead of collapsing to keep.
                suitability = qmeta.get("method_suitability", 0.5)
                if A >= 0.40 and F >= 0.42 and C <= 0.94 and Q >= 0.18 and suitability >= args.fallback_min_method_suitability:
                    fallback_valid.append(("fallback_balanced", Q, cand, edited_blocks, qmeta, target_idx))
                elif args.enable_active_rescue:
                    cand_text_for_rescue = "\n\n".join(cand.get("new_blocks", []))
                    next_block_for_rescue = base_blocks[target_idx + 1] if target_idx + 1 < len(base_blocks) else ""
                    ok_rescue, rescue_reason = is_quality_rescue_candidate(cand, base_blocks[target_idx], cand_text_for_rescue, next_block_for_rescue, qmeta)
                    info["quality_rescue_pass"] = ok_rescue
                    info["quality_rescue_reason"] = rescue_reason
                    if ok_rescue:
                        rescue_valid.append(("quality_rescue", Q, cand, edited_blocks, qmeta, target_idx))

    # Deterministic active fallback:
    # If teacher candidates are all rejected, try a minimal local clarification on top targets.
    # This keeps the method active without relaxing structural safety gates.
    if not valid and not fallback_valid and args.enable_safe_minimal_fallback:
        expanded_target_indices = []
        for target in targets[: max(1, args.safe_minimal_topk)]:
            base_tidx = int(target["idx"])
            for ridx in find_retarget_indices(base_blocks, base_tidx, window=args.retarget_window):
                if ridx not in expanded_target_indices:
                    expanded_target_indices.append(ridx)

        for target_idx in expanded_target_indices[: max(1, args.safe_minimal_topk * 2)]:
            next_block = base_blocks[target_idx + 1] if target_idx + 1 < len(base_blocks) else ""
            prev_block = base_blocks[target_idx - 1] if target_idx - 1 >= 0 else ""

            deterministic_cands = []
            base_min = make_safe_minimal_candidate(base_blocks[target_idx], next_block)
            if base_min:
                deterministic_cands.append(base_min)
            deterministic_cands.extend(make_active_repair_candidates(base_blocks[target_idx], next_block, prev_block))
            deterministic_cands.extend(make_retarget_micro_candidates(base_blocks[target_idx], next_block, prev_block))

            for min_cand in deterministic_cands:
                edited_blocks = apply_candidate(base_blocks, target_idx, min_cand, args.max_total_blocks)
                ok, pre_reason = validate_candidate(base_blocks, target_idx, min_cand, edited_blocks, args.max_total_blocks)
                info = {
                    "target_idx": target_idx,
                    "target_1based": target_idx + 1,
                    "cand_type": min_cand.get("type"),
                    "cand_blocks": min_cand.get("new_blocks", []),
                    "prefilter_pass": ok,
                    "prefilter_reason": pre_reason,
                    "rationale": min_cand.get("rationale", ""),
                    "generated_by": min_cand.get("generated_by", "deterministic_active_repair"),
                }
                if not ok:
                    eval_infos.append(info)
                    continue
                base_local_diff = local_difficulty(question, base_blocks, proxy_answer, target_idx)
                Q, qmeta = score_candidate(
                    question,
                    base_blocks,
                    edited_blocks,
                    target_idx,
                    min_cand,
                    proxy_answer,
                    base_ans_ppl,
                    base_local_diff,
                )
                info.update(qmeta)
                info["Q"] = Q
                eval_infos.append(info)
                A = qmeta["Q_terms"]["A_answer_recoverability"]
                F = qmeta["Q_terms"]["F_structural_fidelity"]
                C = qmeta["Q_terms"]["C_edit_cost"]
                suitability = qmeta.get("method_suitability", 0.5)
                if A >= args.safe_minimal_min_A and F >= args.safe_minimal_min_F and C <= args.safe_minimal_max_C and suitability >= args.safe_minimal_min_suitability:
                    fallback_valid.append(("fallback_active_repair", Q, min_cand, edited_blocks, qmeta, target_idx))
                    break
            if fallback_valid:
                break

    if valid:
        valid.sort(key=lambda x: (1 if x[0] == "main" else 0, x[1]), reverse=True)
        tier, score, cand, final_blocks, meta, chosen_target_idx = valid[0]
        changed = True
        reason = f"best_{tier}_candidate"
        chosen_type = cand["type"]
        chosen_blocks = cand["new_blocks"]
    elif fallback_valid:
        fallback_valid.sort(key=lambda x: x[1], reverse=True)
        tier, score, cand, final_blocks, meta, chosen_target_idx = fallback_valid[0]
        changed = True
        reason = "best_fallback_balanced_candidate"
        chosen_type = cand["type"]
        chosen_blocks = cand["new_blocks"]
    elif rescue_valid:
        rescue_valid.sort(key=lambda x: x[1], reverse=True)
        tier, score, cand, final_blocks, meta, chosen_target_idx = rescue_valid[0]
        changed = True
        reason = "best_quality_rescue_candidate"
        chosen_type = cand["type"]
        chosen_blocks = cand["new_blocks"]
    else:
        final_blocks = base_blocks
        changed = False
        reason = "no_valid_candidate"
        score = None
        meta = {}
        chosen_type = "keep"
        chosen_blocks = []
        chosen_target_idx = int(targets[0]["idx"]) if targets else -1

    fixed_cot = blocks_to_text(final_blocks)

    # Final absolute safety net: never output broken latex or changed boxed answer.
    if not latex_balanced(fixed_cot):
        final_blocks = base_blocks
        fixed_cot = base_text
        changed = False
        reason = "safety_revert_latex_unbalanced"
        chosen_type = "keep"
        chosen_blocks = []
        score = None
        meta = {}
    if has_boxed(base_text) and extract_last_boxed(base_text) != extract_last_boxed(fixed_cot):
        final_blocks = base_blocks
        fixed_cot = base_text
        changed = False
        reason = "safety_revert_boxed_changed"
        chosen_type = "keep"
        chosen_blocks = []
        score = None
        meta = {}

    local_before = ""
    local_after = ""
    if 0 <= chosen_target_idx < len(base_blocks):
        local_before = blocks_to_text(base_blocks[max(0, chosen_target_idx - 2): min(len(base_blocks), chosen_target_idx + 3)])
        local_after = blocks_to_text(final_blocks[max(0, chosen_target_idx - 2): min(len(final_blocks), chosen_target_idx + 4)])

    debug = {
        "version": "v10_gapaware_controller_v99_final_quality",
        "changed": changed,
        "reason": reason,
        "chosen_candidate_type": chosen_type,
        "chosen_blocks": chosen_blocks,
        "chosen_score": score,
        "chosen_meta": meta,
        "chosen_target_idx": chosen_target_idx,
        "chosen_target_1based": chosen_target_idx + 1 if chosen_target_idx >= 0 else None,
        "chosen_target_text": base_blocks[chosen_target_idx] if 0 <= chosen_target_idx < len(base_blocks) else "",
        "base_n_blocks": len(base_blocks),
        "final_n_blocks": len(final_blocks),
        "base_words": word_count(base_text),
        "final_words": word_count(fixed_cot),
        "proxy_answer": proxy_answer,
        "target_meta": target_meta,
        "top_targets": [
            {k: t.get(k) for k in ["idx", "block_1based", "R", "O", "D", "S", "O_raw", "D_raw", "S_raw", "editable", "text"]}
            for t in targets
        ],
        "teacher_candidate_count": teacher_candidate_count,
        "main_valid_count": main_valid_count,
        "backup_valid_count": backup_valid_count,
        "fallback_valid_count": len(fallback_valid),
        "rescue_valid_count": len(rescue_valid),
        "candidate_eval_infos": eval_infos,
        "local_before": local_before,
        "changed_region": blocks_to_text(chosen_blocks),
        "local_after": local_after,
    }

    return build_train_record(item, fixed_cot, debug)


def init_student(args: argparse.Namespace) -> None:
    global STUDENT
    if not args.student_model_path:
        print("[WARN] no student model path; using heuristic-only mode")
        STUDENT = None
        return
    if StudentScorer is None or StudentCfg is None:
        print("[WARN] cannot import student scorer; using heuristic-only mode")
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
    parser.add_argument("--max_tokens", type=int, default=1500)

    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--flush_every", type=int, default=5)

    parser.add_argument("--student_model_path", type=str, default="")
    parser.add_argument("--student_device", type=str, default="cuda")
    parser.add_argument("--student_dtype", type=str, default="float16")
    parser.add_argument("--student_max_source_len", type=int, default=1024)
    parser.add_argument("--student_max_target_len", type=int, default=128)

    parser.add_argument("--target_topk", type=int, default=5)
    parser.add_argument("--split_max_blocks", type=int, default=36)
    parser.add_argument("--max_total_blocks", type=int, default=42)
    parser.add_argument("--cons_samples", type=int, default=0)

    # These thresholds are moderate, but structural checks are strict.
    parser.add_argument("--min_q", type=float, default=0.29)
    parser.add_argument("--min_A", type=float, default=0.48)
    parser.add_argument("--min_F", type=float, default=0.48)
    parser.add_argument("--max_C", type=float, default=0.90)

    parser.add_argument("--backup_min_q", type=float, default=0.22)
    parser.add_argument("--backup_min_A", type=float, default=0.42)
    parser.add_argument("--backup_min_F", type=float, default=0.42)
    parser.add_argument("--backup_max_C", type=float, default=0.96)
    parser.add_argument("--min_method_suitability", type=float, default=0.45)
    parser.add_argument("--backup_min_method_suitability", type=float, default=0.38)
    parser.add_argument("--fallback_min_method_suitability", type=float, default=0.45)
    parser.add_argument("--enable_safe_minimal_fallback", action="store_true")
    parser.add_argument("--enable_active_rescue", action="store_true")
    parser.add_argument("--safe_minimal_topk", type=int, default=5)
    parser.add_argument("--retarget_window", type=int, default=2)
    parser.add_argument("--safe_minimal_min_A", type=float, default=0.42)
    parser.add_argument("--safe_minimal_min_F", type=float, default=0.42)
    parser.add_argument("--safe_minimal_max_C", type=float, default=0.96)
    parser.add_argument("--safe_minimal_min_suitability", type=float, default=0.34)

    args = parser.parse_args()

    rows = load_jsonl(args.input_jsonl)
    if args.max_samples and args.max_samples > 0:
        rows = rows[: args.max_samples]

    done_ids = read_done_ids(args.output_jsonl)
    pending = [x for x in rows if str(x.get("sample_id", "")).strip() not in done_ids]

    print(f"[INFO] Loaded rows: {len(rows)}")
    print(f"[INFO] Already done: {len(done_ids)}")
    print(f"[INFO] Pending: {len(pending)}")
    print(f"[INFO] num_workers={args.num_workers}")
    print(f"[INFO] output={args.output_jsonl}")

    init_student(args)

    buf: List[Dict[str, Any]] = []

    def flush():
        nonlocal buf
        if buf:
            append_jsonl(args.output_jsonl, buf)
            print(f"[INFO] flushed {len(buf)} rows")
            buf = []

    if args.num_workers <= 1:
        pbar = tqdm(total=len(pending), desc="v10 final-quality")
        for item in pending:
            sid = str(item.get("sample_id", "")).strip()
            try:
                out = process_one(item, args)
                buf.append(out)
                dbg = out.get("fix_debug", {})
                print(
                    f"[ONE] sid={sid} changed={dbg.get('changed')} "
                    f"type={dbg.get('chosen_candidate_type')} reason={dbg.get('reason')} "
                    f"tcand={dbg.get('teacher_candidate_count')} "
                    f"main={dbg.get('main_valid_count')} backup={dbg.get('backup_valid_count')} "
                    f"Q={dbg.get('chosen_score')}"
                )
                if len(buf) >= args.flush_every:
                    flush()
            except Exception as e:
                print(f"[ERROR] sample_id={sid} failed: {repr(e)}")
            pbar.update(1)
        pbar.close()
    else:
        with ThreadPoolExecutor(max_workers=args.num_workers) as ex:
            futures = {ex.submit(process_one, item, args): item for item in pending}
            pbar = tqdm(total=len(pending), desc="v10 final-quality")
            for fut in as_completed(futures):
                item = futures[fut]
                sid = str(item.get("sample_id", "")).strip()
                try:
                    out = fut.result()
                    buf.append(out)
                    if len(buf) >= args.flush_every:
                        flush()
                except Exception as e:
                    print(f"[ERROR] sample_id={sid} failed: {repr(e)}")
                pbar.update(1)
            pbar.close()

    flush()
    print(f"[DONE] Saved to: {args.output_jsonl}")


if __name__ == "__main__":
    main()
