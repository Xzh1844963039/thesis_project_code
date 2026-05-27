#gap_repro/fix_existing_cot_local_step_v8_student_signal_minfix_softgate.py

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

CAND_TYPES = [
    "step_split",
    "bridge_insert",
    "var_clarify",
    "local_simplify",
]

TYPE_BONUS = {
    "step_split": 0.30,
    "bridge_insert": 0.18,
    "var_clarify": 0.28,
    "local_simplify": 0.26,
}


# -----------------------------
# io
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
    with open(path, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


# -----------------------------
# student
# -----------------------------
def get_student(
    model_path: str,
    device: str,
    dtype: str,
    max_source_len: int,
    max_target_len: int,
) -> StudentScorer:
    global STUDENT
    with STUDENT_LOCK:
        if STUDENT is None:
            cfg = StudentCfg(
                model_path=model_path,
                device=device,
                dtype=dtype,
                max_source_len=max_source_len,
                max_target_len=max_target_len,
            )
            STUDENT = StudentScorer(cfg)
    return STUDENT


# -----------------------------
# text utils
# -----------------------------
def normalize_text(s: str) -> str:
    s = (s or "").replace("\r", "\n").strip()
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s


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


def split_steps(text: str, split_max_steps: int = 12) -> List[str]:
    text = normalize_text(text)
    if not text:
        return []

    lines = [x.strip() for x in text.split("\n") if x.strip()]
    if 4 <= len(lines) <= split_max_steps + 3:
        return lines[: max(1, split_max_steps + 3)]

    parts = re.split(r"(?=(?:^|\s)(?:Step\s*\d+[:.]|\d+[.)]|#{2,4}\s*Step\s*\d+))", text)
    parts = [x.strip() for x in parts if x.strip()]
    if 4 <= len(parts) <= split_max_steps + 3:
        return parts[: max(1, split_max_steps + 3)]

    sents = re.split(r"(?<=[\.\!\?。])\s+", text)
    sents = [x.strip() for x in sents if x.strip()]
    if not sents:
        return [text]

    if len(sents) <= split_max_steps + 3:
        return sents

    # 合并成最多 split_max_steps 段，避免过碎
    chunks = []
    buf = []
    target = max(1, math.ceil(len(sents) / split_max_steps))
    for s in sents:
        buf.append(s)
        if len(buf) >= target:
            chunks.append(" ".join(buf).strip())
            buf = []
    if buf:
        chunks.append(" ".join(buf).strip())
    return chunks[:split_max_steps]


def join_steps(steps: List[str]) -> str:
    return "\n".join([normalize_text(str(x)) for x in steps if normalize_text(str(x))]).strip()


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
    return toks


def local_anchor_overlap(a: str, b: str) -> float:
    aa = set(extract_anchor_tokens(a))
    bb = set(extract_anchor_tokens(b))
    if not aa:
        return 1.0
    return len(aa & bb) / max(1, len(aa))


def clip_words(text: str, max_words: int) -> str:
    ws = re.findall(r"\S+", text or "")
    if len(ws) <= max_words:
        return normalize_text(text)
    return normalize_text(" ".join(ws[:max_words]))


def is_final_answer_step(step: str) -> bool:
    low = (step or "").lower()
    if has_boxed(step):
        return True
    cues = [
        "final answer",
        "the answer is",
        "thus the answer",
        "therefore the answer",
        "hence the answer",
        "so the answer",
    ]
    return any(x in low for x in cues)


def extract_proxy_final_answer(existing_cot: str) -> str:
    text = normalize_text(existing_cot)
    if not text:
        return ""

    boxed = extract_last_boxed(text)
    if boxed:
        return boxed.strip()

    m = re.search(r"(Final Answer|Answer)\s*[:：]\s*([^\n\r]+)", text, flags=re.I)
    if m:
        return m.group(2).strip()

    nums = re.findall(r"(-?\d+\s*/\s*\d+|-?\d+\.\d+|-?\d+)", text)
    if nums:
        return nums[-1].strip()

    lines = [x.strip() for x in text.splitlines() if x.strip()]
    return lines[-1] if lines else ""


# -----------------------------
# target selection
# -----------------------------
def _safe_float(x, default=0.0):
    try:
        v = float(x)
        if math.isnan(v) or math.isinf(v):
            return default
        return v
    except Exception:
        return default


def v3_like_step_score(step: str, idx: int, n_steps: int) -> float:
    words = len(re.findall(r"\S+", step))
    anchors = count_math_anchors(step)
    low = step.lower()

    score = 0.0
    score += min(words / 40.0, 2.5)
    if anchors >= 3:
        score += 0.9
    if "=" in step:
        score += 0.5
    if any(x in low for x in ["therefore", "thus", "hence", "so", "it follows"]):
        score += 0.6
    if any(x in low for x in ["obviously", "clearly", "directly", "immediately"]):
        score += 0.8

    score += 0.55 * (idx / max(1, n_steps - 1))

    # 避免改 final answer 附近
    if idx >= n_steps - 2:
        score -= 3.0
    if is_final_answer_step(step):
        score -= 4.0

    return score


def choose_targets(
    student: StudentScorer,
    q: str,
    steps: List[str],
    gold_answer: str,
    topk: int,
) -> List[Dict[str, Any]]:
    try:
        with STUDENT_LOCK:
            infos = analyze_steps_with_student(student, q, steps, gold_answer, cons_samples=0)
    except Exception:
        infos = [{} for _ in steps]

    n = len(steps)
    out = []

    for i, s in enumerate(steps):
        if i >= n - 2:
            continue
        if is_final_answer_step(s):
            continue

        info = infos[i] if i < len(infos) else {}
        heur = v3_like_step_score(s, i, n)
        delta = max(0.0, _safe_float(info.get("delta_ans_ppl", 0.0), 0.0))
        ent = max(0.0, _safe_float(info.get("step_entropy", 0.0), 0.0))
        jump = max(0.0, _safe_float(info.get("jump_score", 0.0), 0.0))
        margin = _safe_float(info.get("step_margin", 0.0), 0.0)

        hybrid = 0.70 * heur + 0.70 * delta + 0.22 * ent + 0.22 * jump - 0.10 * margin

        out.append({
            "idx": i,
            "score": hybrid,
            "heur": heur,
            "step_info": info,
        })

    out.sort(key=lambda x: x["score"], reverse=True)

    if not out:
        idx = max(0, len(steps) - 3)
        return [{"idx": idx, "score": 0.0, "heur": 0.0, "step_info": {}}]

    return out[: max(1, topk)]


# -----------------------------
# prompt / api / parse
# -----------------------------
def build_feedback(target: Dict[str, Any]) -> str:
    info = target.get("step_info", {}) or {}
    return (
        f'- step_entropy={_safe_float(info.get("step_entropy", 0.0), 0.0):.4f}\n'
        f'- step_margin={_safe_float(info.get("step_margin", 0.0), 0.0):.4f}\n'
        f'- delta_ans_ppl={_safe_float(info.get("delta_ans_ppl", 0.0), 0.0):.4f}\n'
        f'- jump_score={_safe_float(info.get("jump_score", 0.0), 0.0):.4f}\n'
        "Interpretation: this step may be difficult for a smaller student model. "
        "Make only a minimal local clarification. Do not rewrite the final answer."
    )


def build_prompt(question: str, steps: List[str], target_idx: int, feedback: str) -> str:
    step_block = "\n".join([f"Step {i+1}: {s}" for i, s in enumerate(steps)])
    target_step = steps[target_idx]

    prev_text = "\n".join([f"Step {i+1}: {steps[i]}" for i in range(max(0, target_idx - 2), target_idx)])
    next_text = "\n".join([f"Step {i+1}: {steps[i]}" for i in range(target_idx + 1, min(len(steps), target_idx + 3))])

    if not prev_text.strip():
        prev_text = "(empty)"
    if not next_text.strip():
        next_text = "(empty)"

    return f"""
You are repairing ONE interior step of an existing math chain-of-thought.

Your goal is minimal fixing:
- reduce one hidden jump,
- clarify one variable or equation,
- split one dense reasoning step if useful,
- preserve the original solution structure,
- preserve all important equations, numbers, variables, and final answer.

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

Rules:
- Every field must be a real local candidate.
- step_split must use " || " to separate exactly 2 short steps.
- bridge_insert must be one short bridge step to insert AFTER the target step.
- var_clarify must be one clarified replacement for the target step.
- local_simplify must be one concise replacement for the target step.
- Do NOT output the whole solution.
- Do NOT edit or mention the final boxed answer.
- Do NOT introduce new assumptions.
- Do NOT remove key equations or numbers.
- Keep each candidate short and local.
- No markdown fences.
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
    models = [model]
    if fallback_model and fallback_model.strip() and fallback_model != model:
        models.append(fallback_model)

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

    def clean_step(s: str) -> str:
        s = normalize_text(str(s))
        s = re.sub(r"^Step\s*\d+\s*:\s*", "", s, flags=re.I).strip()
        s = re.sub(r"^[-*]\s*", "", s).strip()
        return clip_words(s, 32)

    out = []
    for typ in CAND_TYPES:
        text = normalize_text(str(obj.get(typ, "") or ""))
        if not text:
            continue

        if typ == "step_split":
            parts = [clean_step(x) for x in text.split("||")]
            parts = [x for x in parts if x]
            if len(parts) >= 2:
                out.append({"type": typ, "new_steps": parts[:2]})
        else:
            one = clean_step(text)
            if one:
                out.append({"type": typ, "new_steps": [one]})

    return out


# -----------------------------
# soft gate
# -----------------------------
def has_obvious_truncation(text: str) -> bool:
    s = normalize_text(text)
    if not s:
        return True

    # 明显截断结尾
    bad_ends = [
        r"\\frac\s*\{[^}]*$",
        r"\\sqrt\s*\{[^}]*$",
        r"\\left\s*$",
        r"\\right\s*$",
        r"\\ln\s*\([^)]*$",
        r"\\log\s*_\{?[^}]*$",
        r"\[\s*$",
        r"\\\[\s*$",
        r"\(\s*$",
        r"\{\s*$",
    ]
    for pat in bad_ends:
        if re.search(pat, s):
            return True

    # 括号严重不平衡，保守一点，不要求完全严格
    if s.count("\\[") != s.count("\\]"):
        return True
    if s.count("{") + 2 < s.count("}"):
        return True
    if s.count("}") + 2 < s.count("{"):
        return True

    return False


def looks_like_weird_fragment(text: str) -> bool:
    s = normalize_text(text)
    low = s.lower()

    bad_patterns = [
        r"^\d+\s*:\s*\d+\s+option",
        r"^[-*]\s*$",
        r"^#+\s*",
        r"```",
        r"<\|im_",
        r"return json",
        r"full existing solution",
        r"target step",
        r"problem:",
        r"final answer\s*[:：]?\s*$",
    ]
    for pat in bad_patterns:
        if re.search(pat, s, flags=re.I):
            return True

    # 太像完整重写，不是局部候选
    whole_solution_cues = [
        "to solve the problem",
        "we need to solve",
        "let's solve",
        "we will solve",
        "the final answer is",
        "\\boxed",
    ]
    if sum(1 for x in whole_solution_cues if x in low) >= 2:
        return True

    return False


def final_tail_changed(base_steps: List[str], edited_steps: List[str]) -> bool:
    if len(base_steps) < 2 or len(edited_steps) < 2:
        return False
    base_tail = join_steps(base_steps[-2:])
    edit_tail = join_steps(edited_steps[-2:])
    return normalize_text(base_tail) != normalize_text(edit_tail)


def apply_candidate(
    base_steps: List[str],
    target_idx: int,
    cand: Dict[str, Any],
    max_total_steps: int,
) -> List[str]:
    typ = cand["type"]
    new_units = [normalize_text(x) for x in cand.get("new_steps", []) if normalize_text(x)]

    if not new_units:
        return base_steps[:]

    if typ == "bridge_insert":
        out = base_steps[:target_idx + 1] + new_units + base_steps[target_idx + 1:]
    elif typ == "step_split":
        out = base_steps[:target_idx] + new_units[:2] + base_steps[target_idx + 1:]
    elif typ in {"var_clarify", "local_simplify"}:
        out = base_steps[:target_idx] + new_units[:1] + base_steps[target_idx + 1:]
    else:
        out = base_steps[:]

    # 强制保留最后两步，避免 final answer 被改
    if len(base_steps) >= 1 and len(out) >= 1:
        out[-1] = base_steps[-1]
    if len(base_steps) >= 2 and len(out) >= 2:
        out[-2] = base_steps[-2]

    if len(out) > max_total_steps:
        return base_steps[:]

    return out


def cheap_candidate_score(
    base_steps: List[str],
    target_idx: int,
    cand: Dict[str, Any],
) -> Tuple[float, Dict[str, Any]]:
    orig_step = base_steps[target_idx]
    new_steps = cand.get("new_steps", [])
    typ = cand.get("type", "")
    local_text = join_steps(new_steps)

    overlap = local_anchor_overlap(orig_step, local_text)
    has_math = bool(re.search(r"-?\d|=|\\[A-Za-z]+|\b[a-zA-Z]\b", local_text))
    anchor_bonus = min(1.0, overlap + (0.12 if has_math else 0.0))
    type_bonus = TYPE_BONUS.get(typ, 0.0)

    orig_vocab = set(re.findall(r"[A-Za-z]+", orig_step.lower()))
    new_vocab = set(re.findall(r"[A-Za-z]+", local_text.lower()))
    novelty = len(new_vocab - orig_vocab)
    novelty_bonus = 0.08 if novelty >= 2 else 0.0

    concise_bonus = 0.06 if len(re.findall(r"\S+", local_text)) <= 28 else 0.0

    score = 0.52 * anchor_bonus + 0.50 * type_bonus + novelty_bonus + concise_bonus

    return score, {
        "anchor_overlap": overlap,
        "anchor_bonus": anchor_bonus,
        "type_bonus": type_bonus,
        "novelty_bonus": novelty_bonus,
        "concise_bonus": concise_bonus,
        "has_math": has_math,
    }


def accept_candidate(cand_type: str, score: float, cand_steps: List[str]) -> bool:
    text = join_steps(cand_steps)
    has_anchor = bool(re.search(r"-?\d|=|\\[A-Za-z]+|\b[a-zA-Z]\b", text))

    if not has_anchor:
        return False

    # soft gate 阈值，故意别太严
    if cand_type == "step_split":
        return score >= 0.42 and len(cand_steps) == 2
    if cand_type == "bridge_insert":
        return score >= 0.45
    if cand_type == "var_clarify":
        return score >= 0.38
    if cand_type == "local_simplify":
        return score >= 0.40
    return score >= 0.42


def quality_gate(
    base_steps: List[str],
    edited_steps: List[str],
    target_idx: int,
    cand: Dict[str, Any],
    max_total_steps: int,
) -> Tuple[bool, str]:
    base_text = join_steps(base_steps)
    new_text = join_steps(edited_steps)
    local_text = join_steps(cand.get("new_steps", []))

    if not new_text.strip():
        return False, "blank"

    if not local_text.strip():
        return False, "empty_local"

    if final_tail_changed(base_steps, edited_steps):
        return False, "final_tail_changed"

    if has_boxed(base_text) and not has_boxed(new_text):
        return False, "lost_boxed"

    if len(edited_steps) > max_total_steps:
        return False, "too_many_steps"

    base_words = len(re.findall(r"\S+", base_text))
    new_words = len(re.findall(r"\S+", new_text))
    local_words = len(re.findall(r"\S+", local_text))

    ratio = new_words / max(base_words, 1)

    # soft，但拦明显异常
    if ratio < 0.88:
        return False, "too_short_global"
    if ratio > 1.16:
        return False, "too_long_global"

    if local_words > 36:
        return False, "local_too_long"

    if has_obvious_truncation(local_text):
        return False, "truncated_local"

    if looks_like_weird_fragment(local_text):
        return False, "weird_fragment"

    overlap = local_anchor_overlap(base_steps[target_idx], local_text)

    # 这里不要太严，只拦完全不相关
    if overlap < 0.03 and count_math_anchors(base_steps[target_idx]) >= 2:
        return False, "anchor_too_low"

    # 避免 candidate 把原 step 的数学内容大量删掉
    base_anchor = count_math_anchors(base_steps[target_idx])
    local_anchor = count_math_anchors(local_text)
    if base_anchor >= 4 and local_anchor < 1:
        return False, "lost_local_math_anchor"

    return True, "ok"


# -----------------------------
# main process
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
    max_total_steps: int,
) -> Dict:
    q = str(item.get("question", "")).strip()
    existing_cot = extract_existing_cot(item)

    gold_answer = str(
        item.get("gold_answer", "")
        or item.get("final_answer", "")
        or item.get("answer", "")
        or extract_proxy_final_answer(existing_cot)
    ).strip()

    if not q or not existing_cot:
        raise ValueError("missing question or existing cot")

    base_steps = split_steps(existing_cot, split_max_steps=split_max_steps)
    if len(base_steps) < 3:
        raise ValueError("too_few_steps")

    student = get_student(
        student_model_path,
        student_device,
        student_dtype,
        student_max_source_len,
        student_max_target_len,
    )

    targets = choose_targets(student, q, base_steps, gold_answer, topk=target_topk)

    all_eval_infos = []
    valid = []

    for target in targets:
        target_idx = int(target["idx"])
        prompt = build_prompt(q, base_steps, target_idx, build_feedback(target))

        raw, actual_model = teacher_generate(
            prompt=prompt,
            model=model,
            fallback_model=fallback_model,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
        )

        cands = parse_candidates_json(raw)

        all_eval_infos.append({
            "target_idx": target_idx,
            "target_1based": target_idx + 1,
            "target_score": float(target.get("score", 0.0)),
            "actual_model": actual_model,
            "raw_preview": raw[:240],
            "n_candidates": len(cands),
        })

        for cand in cands:
            edited_steps = apply_candidate(
                base_steps,
                target_idx,
                cand,
                max_total_steps=max_total_steps,
            )

            changed = join_steps(edited_steps) != join_steps(base_steps)
            ok, gate_reason = quality_gate(
                base_steps,
                edited_steps,
                target_idx,
                cand,
                max_total_steps=max_total_steps,
            )

            score, meta = cheap_candidate_score(base_steps, target_idx, cand)
            accepted = bool(changed and ok and accept_candidate(cand["type"], score, cand["new_steps"]))

            eval_item = {
                "target_idx": target_idx,
                "target_1based": target_idx + 1,
                "cand_type": cand["type"],
                "cand_steps": cand["new_steps"],
                "changed": changed,
                "gate_ok": ok,
                "gate_reason": gate_reason,
                "cheap_score": score,
                "accepted": accepted,
                **meta,
            }
            all_eval_infos.append(eval_item)

            if accepted:
                valid.append((score, cand, edited_steps, meta, target_idx, gate_reason))

    if valid:
        valid.sort(key=lambda x: x[0], reverse=True)
        best_score, best_cand, best_steps, best_meta, chosen_target_idx, gate_reason = valid[0]
        changed = True
        chosen_type = best_cand["type"]
        chosen_steps = best_cand.get("new_steps", [])
        fixed_cot = join_steps(best_steps)
        reason = "best_valid_local_candidate"
        final_n_steps = len(best_steps)
        chosen_score = best_score
        chosen_meta = best_meta
    else:
        changed = False
        chosen_type = "keep"
        chosen_steps = []
        chosen_target_idx = int(targets[0]["idx"]) if targets else 0
        fixed_cot = join_steps(base_steps)
        reason = "no_valid_candidate_keep_original"
        final_n_steps = len(base_steps)
        chosen_score = 0.0
        chosen_meta = {}

    base_text = join_steps(base_steps)

    debug_info = {
        "version": "v8_student_signal_minfix_softgate",
        "changed": bool(changed),
        "fallback": not bool(changed),
        "reason": reason,
        "chosen_target_idx": chosen_target_idx,
        "chosen_target_1based": chosen_target_idx + 1,
        "chosen_candidate_type": chosen_type,
        "chosen_candidate_steps": chosen_steps,
        "chosen_score": chosen_score,
        "chosen_meta": chosen_meta,
        "base_n_steps": len(base_steps),
        "final_n_steps": final_n_steps,
        "base_words": len(re.findall(r"\S+", base_text)),
        "final_words": len(re.findall(r"\S+", fixed_cot)),
        "candidate_eval_infos": all_eval_infos,
    }

    return build_train_record(item, fixed_cot, debug_info)


# -----------------------------
# cli
# -----------------------------
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input_jsonl",
        type=str,
        default="/data/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_final.jsonl",
    )
    parser.add_argument(
        "--output_jsonl",
        type=str,
        default="/data/xzh/gap_repro/data/srft_openr1_math_46k_fixed100_gpt4omini_cot_v8_student_signal_minfix_softgate.jsonl",
    )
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
    print(f"num_workers={args.num_workers}")
    print(f"teacher_model={args.model}")
    print(f"fallback_model={args.fallback_model}")
    print(f"student_model_path={args.student_model_path}")
    print(f"split_max_steps={args.split_max_steps}")
    print(f"target_topk={args.target_topk}")
    print(f"max_total_steps={args.max_total_steps}")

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

    with ThreadPoolExecutor(max_workers=args.num_workers) as ex:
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
                args.max_total_steps,
            )
            futures[fut] = item

        pbar = tqdm(total=len(pending), desc="Local step fix v8 softgate")

        for fut in as_completed(futures):
            item = futures[fut]
            sid = str(item.get("sample_id", "")).strip()

            try:
                out = fut.result()
                dbg = out.get("fix_debug", {})

                if dbg.get("changed", False):
                    changed_counter += 1

                cand_type = str(dbg.get("chosen_candidate_type", "keep"))
                reason = str(dbg.get("reason", "unknown"))

                cand_counter[cand_type] += 1
                reason_counter[reason] += 1
                base_steps_list.append(int(dbg.get("base_n_steps", 0) or 0))

                buffer.append(out)
                if len(buffer) >= args.flush_every:
                    flush()

                pbar.set_postfix({
                    "changed": changed_counter,
                    "type": cand_type,
                    "steps": f'{dbg.get("base_n_steps", "?")}->{dbg.get("final_n_steps", "?")}',
                })

            except Exception as e:
                print(f"[ERROR] sample_id={sid} failed: {e}")

            pbar.update(1)

        pbar.close()

    flush()

    total_done = len(pending)
    changed_ratio = changed_counter / total_done if total_done > 0 else 0.0
    avg_base_steps = sum(base_steps_list) / len(base_steps_list) if base_steps_list else 0.0
    max_base_steps = max(base_steps_list) if base_steps_list else 0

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