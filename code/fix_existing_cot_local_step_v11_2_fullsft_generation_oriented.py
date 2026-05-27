# gap_repro/fix_existing_cot_local_step_v11_2_fullsft_generation_oriented.py
# -*- coding: utf-8 -*-
"""
V11.1 Full-SFT-Oriented Minimal FixCoT

Goal:
    Optimize fixed CoTs for full SFT final generation performance, not for human-readable tutoring.

Core design:
    1. Preserve the original teacher trajectory as much as possible.
    2. Only fix local generation bottlenecks that affect the next 1-2 reasoning steps.
    3. Allowed operations only:
        - step_split
        - local_explicitification
        - micro_bridge
    4. Disallowed operations:
        - pedagogical_rewrite
        - broad local_clarification
        - local_correction unless it is only an operation explicitification
        - safe_minimal filler
        - answer-near/final-summary edits
    5. A candidate must add concrete operation information and preserve local symbolic trajectory.

Output format is compatible with prior gap_repro training JSONL:
    sample_id, orig_idx, text, question, answer, data_source, ability, extra_info, fix_debug
"""

import argparse
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

from tqdm import tqdm
from llm_api import call_llm

SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."

ALLOWED_TYPES = {"step_split", "local_explicitification", "micro_bridge"}

GENERIC_BAD_PHRASES = [
    "this means", "we can see", "it is clear", "clearly", "obviously",
    "therefore", "thus", "now we", "so we", "we note that",
    "it follows that", "the answer is", "final answer",
]

OPERATION_TERMS = [
    "substitute", "substituting", "plug", "clear the denominator", "multiply both sides",
    "divide both sides", "rewrite", "standard form", "common denominator", "combine",
    "simplify", "factor", "expand", "use the constraint", "constraint", "condition",
    "case", "remaining", "remainder", "mod", "cycle", "parity", "complement",
    "count", "ratio", "probability", "solve for", "compare", "equivalent", "using",
]


SPLIT_ANCHOR_TERMS = [
    "substitute", "substituting", "plug", "plugging", "rewrite", "rewriting",
    "clear the denominator", "denominator", "factor", "factoring",
    "quadratic formula", "common denominator", "ratio", "proportion",
    "complement", "remainder", "cycle", "case", "pythagorean", "heron",
    "bisector", "orthogonal", "rotate", "constraint", "condition"
]

BAD_BRIDGE_PHRASES = [
    "next equation", "next expression", "next relation", "next formula",
    "previous relation", "remaining plaintext letters", "identify the domain",
    "combine the plaintext letters", "analyze the distribution",
]


# -----------------------------
# IO
# -----------------------------
def normalize_text(s: str) -> str:
    s = (s or "").replace("\r", "\n").strip()
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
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
                pass
    return done


def append_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


# -----------------------------
# Basic parsing
# -----------------------------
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


def blocks_to_text(blocks: List[str]) -> str:
    return "\n\n".join([normalize_text(b) for b in blocks if normalize_text(b)]).strip()


def split_into_blocks(text: str, max_blocks: int = 36) -> List[str]:
    """Structure-preserving splitter. Display math is kept atomic."""
    text = normalize_text(text)
    if not text:
        return []

    raw_lines = [x.rstrip() for x in text.split("\n") if x.strip()]
    blocks, cur_text, math_buf = [], [], []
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
        if "\\[" in s or "$$" in s:
            flush_text()
            in_math = True
            math_buf.append(s)
            if "\\]" in s or (s.count("$$") >= 2):
                in_math = False
                flush_math()
            continue
        if in_math:
            math_buf.append(s)
            if "\\]" in s or "$$" in s:
                in_math = False
                flush_math()
            continue
        if re.match(r"^(#+\s+|[-*]\s+|\d+[.)]\s+)", s):
            flush_text()
            blocks.append(s)
            continue
        if len(s) <= 120 and (s.endswith(":") or re.match(r"^(Case|Step)\b", s, flags=re.I)):
            flush_text()
            blocks.append(s)
            continue
        cur_text.append(s)
    flush_text()
    flush_math()

    # If too many blocks, merge small adjacent natural-language blocks conservatively.
    while len(blocks) > max_blocks:
        best = None
        for i in range(len(blocks) - 1):
            if is_display_math_only(blocks[i]) or is_display_math_only(blocks[i + 1]):
                continue
            cost = word_count(blocks[i]) + word_count(blocks[i + 1])
            if best is None or cost < best[0]:
                best = (cost, i)
        if best is None:
            break
        i = best[1]
        blocks = blocks[:i] + [blocks[i] + " " + blocks[i + 1]] + blocks[i + 2:]
    return blocks


# -----------------------------
# Text / math utilities
# -----------------------------
def word_count(s: str) -> int:
    return len(re.findall(r"\S+", s or ""))


def math_anchors(s: str) -> List[str]:
    s = s or ""
    out = []
    out += re.findall(r"\$[^$]{1,120}\$", s)
    out += re.findall(r"\\[a-zA-Z]+", s)
    out += re.findall(r"-?\d+(?:\.\d+)?", s)
    out += re.findall(r"[A-Za-z]+_?\{?\d*\}?", s)
    return [x.strip().lower() for x in out if x.strip()]


def count_math_anchors(s: str) -> int:
    return len(math_anchors(s))


def anchor_overlap(a: str, b: str) -> float:
    A = set(math_anchors(a))
    B = set(math_anchors(b))
    if not A:
        return 1.0 if not B else 0.5
    return len(A & B) / max(1, len(A))


def lexical_jaccard(a: str, b: str) -> float:
    A = {x.lower() for x in re.findall(r"[A-Za-z0-9_]+", a or "") if len(x) > 1}
    B = {x.lower() for x in re.findall(r"[A-Za-z0-9_]+", b or "") if len(x) > 1}
    if not A and not B:
        return 1.0
    return len(A & B) / max(1, len(A | B))


def is_display_math_only(s: str) -> bool:
    t = normalize_text(s)
    if not t:
        return False
    if t.startswith("\\[") or t.endswith("\\]") or t.startswith("$$") or t.endswith("$$"):
        return True
    # mostly formula symbols and very few words
    letters = re.findall(r"[A-Za-z]+", t)
    return ("=" in t or "\\frac" in t or "\\sum" in t) and len(letters) <= 4 and word_count(t) <= 12


def is_heading(s: str) -> bool:
    t = normalize_text(s)
    return bool(re.match(r"^(#+\s+|Case\s+\d+\s*:|Step\s+\d+\s*:)", t, flags=re.I))


def is_final_answer_like(s: str) -> bool:
    low = normalize_text(s).lower()
    return "\\boxed" in low or "final answer" in low or "therefore, the answer" in low or "thus, the answer" in low


def is_list_or_definition_block(s: str) -> bool:
    t = normalize_text(s)
    low = t.lower()
    if re.match(r"^\s*[-*]\s+", t) or re.match(r"^\s*\d+[.)]\s+", t):
        return True
    if any(x in low for x in ["we define", "is defined as", "definition", "where:"]):
        return True
    return False


def is_answer_near_region(blocks: List[str], idx: int, lookahead: int = 4) -> bool:
    tail = normalize_text("\n".join(blocks[idx:min(len(blocks), idx + lookahead)])).lower()
    return "\\boxed" in tail or "final answer" in tail or "therefore, the answer" in tail or "thus, the answer" in tail


def locally_editable(blocks: List[str], idx: int) -> Tuple[bool, str]:
    if idx < 0 or idx >= len(blocks):
        return False, "bad_idx"
    b = blocks[idx]
    if word_count(b) < 6:
        return False, "too_short"
    if is_display_math_only(b) or is_heading(b) or is_final_answer_like(b) or is_list_or_definition_block(b):
        return False, "protected_block"
    if is_answer_near_region(blocks, idx):
        return False, "answer_near"
    if "\\[" in b or "\\]" in b or "$$" in b:
        return False, "display_delimiter"
    return True, "ok"


# -----------------------------
# Target scoring: generation bottleneck, not readability bottleneck
# -----------------------------
def target_score(blocks: List[str], idx: int) -> Tuple[float, Dict[str, Any]]:
    b = blocks[idx]
    n = blocks[idx + 1] if idx + 1 < len(blocks) else ""
    low = b.lower()
    wc = word_count(b)
    anchors = count_math_anchors(b)
    next_math = is_display_math_only(n) or "=" in n or count_math_anchors(n) >= 2

    multi_ops = sum(1 for x in [" and ", " then ", " substitute", " substituting", " simplify", " rearrange", " solve", " case", " if ", " when ", " so "] if x in low)
    hidden_op = sum(1 for x in OPERATION_TERMS if x in low)
    formula_jump = 1.0 if next_math and (b.endswith(":") or anchors >= 1 or hidden_op > 0) else 0.0
    compressed = min(1.0, max(0.0, (wc - 22) / 35.0))

    penalty = 0.0
    if any(x in low for x in ["final", "answer", "therefore", "thus", "we are done"]):
        penalty += 0.5
    if is_list_or_definition_block(b) or is_display_math_only(b):
        penalty += 1.0

    score = 0.35 * formula_jump + 0.25 * min(1.0, hidden_op / 2.0) + 0.25 * min(1.0, multi_ops / 2.0) + 0.15 * compressed - penalty
    return score, {
        "idx": idx,
        "score": score,
        "formula_jump": formula_jump,
        "hidden_op": hidden_op,
        "multi_ops": multi_ops,
        "compressed": compressed,
        "word_count": wc,
        "anchors": anchors,
    }


def choose_targets(blocks: List[str], topk: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    metas = []
    for i in range(len(blocks)):
        ok, reason = locally_editable(blocks, i)
        sc, meta = target_score(blocks, i) if ok else (0.0, {"idx": i, "score": -999, "reject": reason})
        meta["editable"] = ok
        meta["reject_reason"] = reason
        metas.append(meta)
    targets = [m for m in metas if m.get("editable") and m.get("score", 0) > 0.18]
    targets.sort(key=lambda x: x["score"], reverse=True)
    return targets[:max(1, topk)], metas


# -----------------------------
# Prompt / LLM candidates


def has_concrete_operation_anchor(s: str) -> bool:
    low = normalize_text(s).lower()
    if "=" in low or "\\frac" in low:
        return True
    return any(t in low for t in SPLIT_ANCHOR_TERMS)

def split_is_only_formatting(target: str, new_blocks: List[str]) -> bool:
    t = normalize_text(target)
    joined = " ".join(normalize_text(x) for x in new_blocks if normalize_text(x))
    if lexical_jaccard(t, joined) < 0.92:
        return False
    return not any(has_concrete_operation_anchor(x) for x in new_blocks)

def bridge_has_specific_operation(cand_text: str, next_block: str) -> bool:
    low = normalize_text(cand_text).lower()
    if any(p in low for p in BAD_BRIDGE_PHRASES):
        return False
    specific_terms = [
        "substituting", "substitute", "common denominator", "denominator",
        "factoring", "quadratic formula", "complement", "remainder", "cycle",
        "ratio", "constraint", "condition", "using heron", "pythagorean"
    ]
    if any(t in low for t in specific_terms):
        return True
    return False

# -----------------------------

BAD_GENERIC_MICRO_BRIDGES = [
    "substituting this into the earlier equation gives the resulting formula",
    "substituting this into the previous relation gives the next equation",
    "using this ratio gives the next equation",
    "next, we will identify the domain where the function is defined",
    "next, we will identify the remaining plaintext letters",
]

def is_bad_generic_micro_bridge(cand_text: str, target: str, prev_block: str = "", next_block: str = "") -> bool:
    c = normalize_text(cand_text).lower()
    t = normalize_text(target).lower()
    local = normalize_text(prev_block + " " + target + " " + next_block).lower()

    if any(x in c for x in BAD_GENERIC_MICRO_BRIDGES):
        return True

    if any(k in t for k in [
        "now substituting", "substituting back", "substitute ", "now we substitute",
        "substituting this back", "using the angle bisector theorem"
    ]) and any(k in c for k in ["substitut", "using this", "gives the resulting formula", "gives the next equation"]):
        return True

    concrete_ops = [
        "substitute", "clear the denominator", "factor", "expand", "solve for",
        "rewrite", "take logarithm", "quadratic formula", "set equal", "combine like terms"
    ]
    if not any(op in c for op in concrete_ops):
        return True

    cand_syms = set(re.findall(r"[A-Za-z]+|\\[a-zA-Z]+|\b\d+\b", cand_text))
    local_syms = set(re.findall(r"[A-Za-z]+|\\[a-zA-Z]+|\b\d+\b", local))
    shared = {s for s in cand_syms if s in local_syms and len(s) >= 2}
    if len(shared) == 0:
        return True
    return False


def explicitification_has_real_operation_gain(cand_text: str, target: str, prev_block: str = "", next_block: str = "") -> bool:
    c = normalize_text(cand_text).lower()
    t = normalize_text(target).lower()
    local = normalize_text(prev_block + " " + target + " " + next_block).lower()

    concrete_ops = [
        "prime factor", "common denominator", "clear the denominator", "rewrite in standard quadratic form",
        "substitute", "solve for", "factor", "expand", "complement", "remainder", "cycle",
        "angle bisector theorem", "quadratic formula", "heron's formula", "orthogonal", "dot product",
        "unit circle", "chord length", "sum constraint", "difference of squares"
    ]
    if not any(op in c and op not in t for op in concrete_ops):
        return False

    vague = [
        "using the relationship", "from the relationship", "using the idea",
        "using the condition", "using the earlier result"
    ]
    if any(v in c for v in vague):
        return False

    if not any(op in local for op in concrete_ops if op in c):
        allowed = ["substitute", "solve for", "factor", "expand", "clear the denominator", "rewrite in standard quadratic form"]
        if not any(op in c for op in allowed):
            return False
    return True

def build_prompt(question: str, blocks: List[str], target_idx: int, target_meta: Dict[str, Any]) -> str:
    prev_ctx = "\n".join([f"Block {i+1}: {blocks[i]}" for i in range(max(0, target_idx - 2), target_idx)]) or "(empty)"
    next_ctx = "\n".join([f"Block {i+1}: {blocks[i]}" for i in range(target_idx + 1, min(len(blocks), target_idx + 3))]) or "(empty)"
    target_text = blocks[target_idx]
    return f"""
You are repairing ONE local generation bottleneck in a math Chain-of-Thought for FULL SFT training.

Goal: make the trajectory easier for a small model to imitate during generation while keeping the original teacher trajectory almost unchanged.
This is NOT a tutoring rewrite task. Do not make the solution more verbose unless you add one concrete operation needed for the next step.

Problem:
{question}

Previous context:
{prev_ctx}

Target block:
Block {target_idx + 1}: {target_text}

Next context:
{next_ctx}

Target metadata:
{json.dumps(target_meta, ensure_ascii=False)}

Allowed candidate types ONLY:
1. step_split: split the target into exactly two local operation blocks, preserving wording.
2. local_explicitification: minimally edit the target to make one hidden operation explicit.
3. micro_bridge: insert one short bridge after the target that connects to the immediately next formula/block.

Return JSON only:
{{
  "candidates": [
    {{"type": "step_split", "new_blocks": ["first local operation", "second local operation"], "rationale": "why this preserves trajectory"}},
    {{"type": "local_explicitification", "new_blocks": ["minimally edited target with one explicit operation"], "rationale": "hidden operation made explicit"}},
    {{"type": "micro_bridge", "new_blocks": ["short bridge to next formula"], "rationale": "connection to next block"}}
  ]
}}

Hard rules:
- No pedagogical rewrite. No broad clarification. No local correction unless it is only operation explicitification.
- Do not change the final answer or any boxed answer.
- Do not introduce new numbers, variables, theorem names, or formulas not present locally.
- Do not paraphrase. If the target is already generation-friendly, return an empty candidates list.
- step_split is allowed ONLY when it exposes a concrete local operation anchor.
- Reject pure formatting changes: do not split only to add a newline or separate two already-clear sentences.
- micro_bridge: max 18 words, and it must name the concrete next operation.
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
        time.sleep(1.2 * (k + 1))
    if last_err is not None:
        raise last_err
    return "", model


def parse_candidates(raw: str) -> List[Dict[str, Any]]:
    txt = normalize_text(raw)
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
        blocks = c.get("new_blocks", [])
        if isinstance(blocks, str):
            blocks = [blocks]
        if not isinstance(blocks, list):
            continue
        cleaned = []
        for b in blocks:
            b = normalize_text(str(b))
            b = re.sub(r"^Block\s*\d+\s*[:.)]\s*", "", b, flags=re.I).strip()
            b = re.sub(r"^Step\s*\d+\s*[:.)]\s*", "", b, flags=re.I).strip()
            if not b or "\\[" in b or "\\]" in b or "$$" in b or "\\boxed" in b:
                continue
            words = re.findall(r"\S+", b)
            if len(words) > 55:
                b = " ".join(words[:55])
            cleaned.append(b)
        if typ == "step_split":
            if len(cleaned) != 2:
                continue
            cleaned = cleaned[:2]
        else:
            if len(cleaned) < 1:
                continue
            cleaned = cleaned[:1]
        out.append({"type": typ, "new_blocks": cleaned, "rationale": normalize_text(str(c.get("rationale", "")))[:220]})
    seen, dedup = set(), []
    for c in out:
        key = (c["type"], " ".join(c["new_blocks"]).lower())
        if key not in seen:
            seen.add(key)
            dedup.append(c)
    return dedup


# -----------------------------
# Candidate application / validation
# -----------------------------
def apply_candidate(blocks: List[str], idx: int, cand: Dict[str, Any], max_total_blocks: int) -> List[str]:
    typ = cand["type"]
    new_blocks = [normalize_text(x) for x in cand.get("new_blocks", []) if normalize_text(x)]
    if typ == "micro_bridge":
        out = blocks[:idx + 1] + new_blocks[:1] + blocks[idx + 1:]
    else:
        out = blocks[:idx] + new_blocks + blocks[idx + 1:]
    return blocks[:] if len(out) > max_total_blocks else out


def operation_gain(cand: Dict[str, Any], target: str, next_block: str) -> float:
    c = normalize_text(" ".join(cand.get("new_blocks", []))).lower()
    t = normalize_text(target).lower()
    gain = 0.0
    for op in OPERATION_TERMS:
        if op in c and op not in t:
            gain += 0.14
    if cand.get("type") == "step_split":
        if any(has_concrete_operation_anchor(x) for x in cand.get("new_blocks", [])):
            gain += 0.08
        else:
            gain -= 0.12
    if cand.get("type") == "micro_bridge":
        if bridge_has_specific_operation(c, next_block):
            gain += 0.14
        else:
            gain -= 0.18
    if any(x in c for x in GENERIC_BAD_PHRASES):
        gain -= 0.25
    return max(0.0, min(1.0, gain))


def trajectory_preservation(blocks: List[str], idx: int, cand: Dict[str, Any]) -> float:
    target = blocks[idx]
    next1 = blocks[idx + 1] if idx + 1 < len(blocks) else ""
    next2 = blocks[idx + 2] if idx + 2 < len(blocks) else ""
    cand_text = normalize_text(" ".join(cand.get("new_blocks", [])))
    before = set(math_anchors(target + " " + next1 + " " + next2))
    after = set(math_anchors(cand_text + " " + next1 + " " + next2))
    term_keep = len(before & after) / max(1, len(before))
    target_keep = 1.0 if cand.get("type") == "micro_bridge" else anchor_overlap(target, cand_text)
    length_pen = 0.0
    if cand.get("type") == "micro_bridge" and word_count(cand_text) > 18:
        length_pen = 0.30
    elif cand.get("type") != "step_split" and word_count(cand_text) > max(12, int(word_count(target) * 1.35) + 8):
        length_pen = 0.20
    return max(0.0, min(1.0, 0.50 * term_keep + 0.40 * target_keep + 0.10 - length_pen))


def validate_candidate(blocks: List[str], idx: int, cand: Dict[str, Any], edited: List[str], max_total_blocks: int) -> Tuple[bool, str, Dict[str, Any]]:
    target = blocks[idx]
    next_block = blocks[idx + 1] if idx + 1 < len(blocks) else ""
    prev_block = blocks[idx - 1] if idx > 0 else ""
    cand_text = normalize_text(" ".join(cand.get("new_blocks", [])))
    meta = {}

    ok, reason = locally_editable(blocks, idx)
    if not ok:
        return False, reason, meta
    if cand.get("type") not in ALLOWED_TYPES:
        return False, "bad_type", meta
    if not cand_text or blocks_to_text(edited) == blocks_to_text(blocks):
        return False, "unchanged", meta
    if len(edited) > max_total_blocks:
        return False, "too_many_blocks", meta
    if "\\[" in cand_text or "\\]" in cand_text or "$$" in cand_text or "\\boxed" in cand_text:
        return False, "unsafe_latex_or_boxed", meta
    low = cand_text.lower()
    if any(x in low for x in GENERIC_BAD_PHRASES):
        return False, "generic_or_answer_phrase", meta
    if any(x in low for x in BAD_GENERIC_MICRO_BRIDGES):
        return False, "bad_generic_generation_phrase", meta

    # No new numeric anchors locally.
    local_nums = set(re.findall(r"-?\d+(?:\.\d+)?", prev_block + " " + target + " " + next_block))
    cand_nums = set(re.findall(r"-?\d+(?:\.\d+)?", cand_text))
    if cand_nums - local_nums:
        return False, "new_number", meta

    op = operation_gain(cand, target, next_block)
    traj = trajectory_preservation(blocks, idx, cand)
    meta.update({"operation_gain": op, "trajectory_preservation": traj})
    if op < 0.12:
        return False, "low_operation_gain", meta
    if traj < 0.68:
        return False, "low_trajectory_preservation", meta

    typ = cand["type"]
    if typ == "micro_bridge":
        if word_count(cand_text) > 18:
            return False, "micro_bridge_too_long", meta
        if not next_block or not ("=" in next_block or count_math_anchors(next_block) >= 2 or is_display_math_only(next_block)):
            return False, "micro_bridge_no_next_formula", meta
        if any(x in low for x in ["we found", "total number", "valid combinations", "minimum price"]):
            return False, "micro_bridge_summary", meta
        if not bridge_has_specific_operation(cand_text, next_block):
            return False, "micro_bridge_not_specific", meta
        if is_bad_generic_micro_bridge(cand_text, target, prev_block, next_block):
            return False, "generic_or_redundant_micro_bridge", meta
    elif typ == "local_explicitification":
        if lexical_jaccard(target, cand_text) < 0.34 and anchor_overlap(target, cand_text) < 0.40:
            return False, "too_much_rewrite", meta
        if word_count(cand_text) > max(12, int(word_count(target) * 1.35) + 8):
            return False, "explicitification_too_long", meta
        if not explicitification_has_real_operation_gain(cand_text, target, prev_block, next_block):
            return False, "explicitification_no_real_operation_gain", meta
    elif typ == "step_split":
        if len(cand.get("new_blocks", [])) != 2:
            return False, "bad_split_count", meta
        joined = " ".join(cand.get("new_blocks", []))
        if anchor_overlap(target, joined) < 0.45:
            return False, "split_loses_anchors", meta
        if word_count(joined) > max(18, int(word_count(target) * 1.35) + 10):
            return False, "split_too_long", meta
        if split_is_only_formatting(target, cand.get("new_blocks", [])):
            return False, "split_only_formatting", meta
        if not any(has_concrete_operation_anchor(x) for x in cand.get("new_blocks", [])):
            return False, "split_no_operation_anchor", meta

    # Avoid final-answer structural damage.
    base_text = blocks_to_text(blocks)
    edited_text = blocks_to_text(edited)
    if base_text.count("\\[") != edited_text.count("\\[") or base_text.count("\\]") != edited_text.count("\\]"):
        return False, "latex_unbalanced", meta
    if "\\boxed" in base_text and re.findall(r"\\boxed\{[^}]+\}", base_text) != re.findall(r"\\boxed\{[^}]+\}", edited_text):
        return False, "boxed_changed", meta

    return True, "ok", meta


def candidate_score(cand: Dict[str, Any], meta: Dict[str, Any], target_meta: Dict[str, Any]) -> float:
    type_bonus = {"step_split": 0.035, "local_explicitification": 0.030, "micro_bridge": 0.020}.get(cand.get("type"), 0.0)
    return 0.42 * meta.get("trajectory_preservation", 0.0) + 0.38 * meta.get("operation_gain", 0.0) + 0.15 * target_meta.get("score", 0.0) + type_bonus


def deterministic_candidates(target: str, next_block: str) -> List[Dict[str, Any]]:
    t = normalize_text(target)
    n = normalize_text(next_block)
    low = t.lower()
    out = []

    def add(typ: str, blocks: List[str], rationale: str):
        blocks = [normalize_text(x) for x in blocks if normalize_text(x)]
        if typ == "step_split" and len(blocks) != 2:
            return
        if typ != "step_split":
            blocks = blocks[:1]
        if blocks:
            out.append({"type": typ, "new_blocks": blocks, "rationale": rationale, "generated_by": "deterministic_v11"})

    if word_count(t) >= 26 and (". " in t or "; " in t):
        parts = re.split(r"(?<=[.;])\s+", t, maxsplit=1)
        if len(parts) == 2 and all(word_count(x) >= 6 for x in parts):
            add("step_split", [parts[0].strip(), parts[1].strip()], "split compressed local operations")
    if "multiplying both sides" in low and ("denominator" in (low + " " + n.lower()) or "\\frac" in n):
        add("local_explicitification", [t.rstrip(":") + " to clear the denominator:"], "make denominator clearing explicit")
    if "substitut" in low and "gives" not in low and ("=" in n or count_math_anchors(n) >= 2):
        add("micro_bridge", ["Substituting this into the earlier equation gives the resulting formula."], "bridge substitution to next equation")
    if "common denominator" in low or ("denominator" in low and "\\frac" in n):
        add("micro_bridge", ["Taking a common denominator gives the resulting fraction."], "bridge denominator operation")
    if "remainder" in low or "cycle" in low:
        add("micro_bridge", ["Only the remainder after full cycles contributes to the sum."], "bridge cycle to remainder")
    if "complement" in low:
        add("micro_bridge", ["Counting the complement and subtracting gives the desired total."], "bridge complement count")
    if "ratio" in low and ("=" in n or "\\frac" in n):
        add("micro_bridge", ["Using this ratio and substituting gives the next equation."], "bridge ratio to equation")
    return out


# -----------------------------
# Output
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
    targets, target_meta = choose_targets(base_blocks, args.target_topk)
    if not targets:
        return build_train_record(item, base_text, {
            "version": "v11_1_fullsft_generation_oriented",
            "changed": False,
            "reason": "no_generation_bottleneck_target",
            "base_n_blocks": len(base_blocks),
            "target_meta": target_meta,
        })

    eval_infos = []
    valid = []
    teacher_candidate_count = 0

    for tmeta in targets:
        idx = int(tmeta["idx"])
        prompt = build_prompt(question, base_blocks, idx, tmeta)
        raw, model_used = call_teacher(prompt, args.model, args.fallback_model, args.temperature, args.top_p, args.max_tokens)
        cands = parse_candidates(raw)
        cands.extend(deterministic_candidates(base_blocks[idx], base_blocks[idx + 1] if idx + 1 < len(base_blocks) else ""))
        teacher_candidate_count += len(cands)

        eval_infos.append({
            "target_idx": idx,
            "target_1based": idx + 1,
            "target_score": tmeta.get("score"),
            "teacher_model": model_used,
            "parsed_candidate_count": len(cands),
            "raw_preview": raw[:300],
        })

        for cand in cands:
            edited = apply_candidate(base_blocks, idx, cand, args.max_total_blocks)
            ok, reason, meta = validate_candidate(base_blocks, idx, cand, edited, args.max_total_blocks)
            score = candidate_score(cand, meta, tmeta) if ok else 0.0
            info = {
                "target_idx": idx,
                "target_1based": idx + 1,
                "cand_type": cand.get("type"),
                "cand_blocks": cand.get("new_blocks", []),
                "prefilter_pass": ok,
                "prefilter_reason": reason,
                "rationale": cand.get("rationale", ""),
                "score": score,
                **meta,
            }
            eval_infos.append(info)
            if ok and score >= args.min_q:
                valid.append((score, cand, edited, meta, idx))

    if not valid:
        return build_train_record(item, base_text, {
            "version": "v11_1_fullsft_generation_oriented",
            "changed": False,
            "reason": "no_valid_generation_candidate",
            "base_n_blocks": len(base_blocks),
            "teacher_candidate_count": teacher_candidate_count,
            "target_meta": target_meta,
            "candidate_eval_infos": eval_infos[-80:],
        })

    valid.sort(key=lambda x: x[0], reverse=True)
    score, cand, final_blocks, meta, chosen_idx = valid[0]
    fixed_cot = blocks_to_text(final_blocks)
    # final safety revert
    if base_text.count("\\[") != fixed_cot.count("\\[") or base_text.count("\\]") != fixed_cot.count("\\]"):
        return build_train_record(item, base_text, {
            "version": "v11_1_fullsft_generation_oriented",
            "changed": False,
            "reason": "safety_revert_latex_unbalanced",
            "base_n_blocks": len(base_blocks),
            "teacher_candidate_count": teacher_candidate_count,
            "target_meta": target_meta,
            "candidate_eval_infos": eval_infos[-80:],
        })

    return build_train_record(item, fixed_cot, {
        "version": "v11_1_fullsft_generation_oriented",
        "changed": True,
        "reason": "best_generation_candidate",
        "chosen_candidate_type": cand.get("type"),
        "chosen_candidate_blocks": cand.get("new_blocks", []),
        "chosen_score": score,
        "chosen_meta": meta,
        "chosen_target_idx": chosen_idx,
        "chosen_target_1based": chosen_idx + 1,
        "chosen_target_text": base_blocks[chosen_idx],
        "changed_region": "\n\n".join(cand.get("new_blocks", [])),
        "local_before": "\n\n".join(base_blocks[max(0, chosen_idx - 1): min(len(base_blocks), chosen_idx + 3)]),
        "local_after": "\n\n".join(final_blocks[max(0, chosen_idx - 1): min(len(final_blocks), chosen_idx + 4)]),
        "base_n_blocks": len(base_blocks),
        "final_n_blocks": len(final_blocks),
        "teacher_candidate_count": teacher_candidate_count,
        "target_meta": target_meta,
        "candidate_eval_infos": eval_infos[-100:],
    })


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input_jsonl", required=True)
    p.add_argument("--output_jsonl", required=True)
    p.add_argument("--max_samples", type=int, default=-1)
    p.add_argument("--model", default="gpt-4o-mini")
    p.add_argument("--fallback_model", default="")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top_p", type=float, default=1.0)
    p.add_argument("--max_tokens", type=int, default=1200)
    p.add_argument("--num_workers", type=int, default=1)
    p.add_argument("--flush_every", type=int, default=5)
    p.add_argument("--target_topk", type=int, default=4)
    p.add_argument("--split_max_blocks", type=int, default=36)
    p.add_argument("--max_total_blocks", type=int, default=42)
    p.add_argument("--min_q", type=float, default=0.46)
    # compatibility args from older scripts; accepted but unused
    p.add_argument("--student_model_path", default="")
    p.add_argument("--student_device", default="cuda")
    p.add_argument("--student_dtype", default="float16")
    p.add_argument("--student_max_source_len", type=int, default=1024)
    p.add_argument("--student_max_target_len", type=int, default=128)
    p.add_argument("--cons_samples", type=int, default=0)
    p.add_argument("--min_A", type=float, default=0.0)
    p.add_argument("--min_F", type=float, default=0.0)
    p.add_argument("--max_C", type=float, default=1.0)
    p.add_argument("--backup_min_q", type=float, default=0.0)
    p.add_argument("--backup_min_A", type=float, default=0.0)
    p.add_argument("--backup_min_F", type=float, default=0.0)
    p.add_argument("--backup_max_C", type=float, default=1.0)
    p.add_argument("--min_method_suitability", type=float, default=0.0)
    p.add_argument("--backup_min_method_suitability", type=float, default=0.0)
    p.add_argument("--fallback_min_method_suitability", type=float, default=0.0)
    p.add_argument("--enable_safe_minimal_fallback", action="store_true")
    p.add_argument("--enable_active_rescue", action="store_true")
    p.add_argument("--safe_minimal_topk", type=int, default=0)
    p.add_argument("--retarget_window", type=int, default=0)
    p.add_argument("--safe_minimal_min_A", type=float, default=0.0)
    p.add_argument("--safe_minimal_min_F", type=float, default=0.0)
    p.add_argument("--safe_minimal_max_C", type=float, default=1.0)
    p.add_argument("--safe_minimal_min_suitability", type=float, default=0.0)
    args = p.parse_args()

    rows = load_jsonl(args.input_jsonl)
    if args.max_samples and args.max_samples > 0:
        rows = rows[:args.max_samples]
    done = read_done_ids(args.output_jsonl)
    todo = [r for r in rows if str(r.get("sample_id", "")).strip() not in done]
    print(f"loaded={len(rows)} done={len(done)} todo={len(todo)} output={args.output_jsonl}", flush=True)

    buf = []
    if args.num_workers <= 1:
        for item in tqdm(todo):
            try:
                out = process_one(item, args)
            except Exception as e:
                cot = extract_existing_cot(item)
                out = build_train_record(item, cot, {"version": "v11_1_fullsft_generation_oriented", "changed": False, "reason": f"error:{type(e).__name__}:{e}"})
            buf.append(out)
            if len(buf) >= args.flush_every:
                append_jsonl(args.output_jsonl, buf)
                buf = []
        append_jsonl(args.output_jsonl, buf)
    else:
        with ThreadPoolExecutor(max_workers=args.num_workers) as ex:
            futs = [ex.submit(process_one, item, args) for item in todo]
            for fut in tqdm(as_completed(futs), total=len(futs)):
                try:
                    out = fut.result()
                except Exception as e:
                    out = {"sample_id": "", "text": "", "question": "", "answer": "", "fix_debug": {"changed": False, "reason": f"error:{type(e).__name__}:{e}"}}
                buf.append(out)
                if len(buf) >= args.flush_every:
                    append_jsonl(args.output_jsonl, buf)
                    buf = []
            append_jsonl(args.output_jsonl, buf)

    # Summary
    try:
        outs = load_jsonl(args.output_jsonl)
        changed = sum(1 for r in outs if r.get("fix_debug", {}).get("changed"))
        types: Dict[str, int] = {}
        reasons: Dict[str, int] = {}
        for r in outs:
            dbg = r.get("fix_debug", {}) or {}
            types[dbg.get("chosen_candidate_type", "keep")] = types.get(dbg.get("chosen_candidate_type", "keep"), 0) + 1
            reasons[dbg.get("reason", "NA")] = reasons.get(dbg.get("reason", "NA"), 0) + 1
        print(f"rows={len(outs)} changed={changed} types={types} reasons_top={sorted(reasons.items(), key=lambda x: -x[1])[:10]}", flush=True)
    except Exception:
        pass


if __name__ == "__main__":
    main()
