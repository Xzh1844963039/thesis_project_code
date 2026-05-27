#gap_repro/fix_existing_cot_local_step_v8_student_signal_minfix.py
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
    "bridge_insert",
    "step_split",
    "var_clarify",
    "local_simplify",
]

TYPE_BONUS = {
    "bridge_insert": 0.32,
    "step_split": 0.28,
    "var_clarify": 0.22,
    "local_simplify": 0.18,
}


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
    if "\\frac" in text:
        toks.append("\\frac")
    if "\\sqrt" in text:
        toks.append("\\sqrt")
    return toks


def local_anchor_overlap(a: str, b: str) -> float:
    aa = set(extract_anchor_tokens(a))
    bb = set(extract_anchor_tokens(b))
    if not aa:
        return 1.0
    return len(aa & bb) / max(1, len(aa))


def is_final_answer_step(step: str) -> bool:
    low = (step or "").lower()
    if has_boxed(step):
        return True
    cues = [
        "final answer",
        "the answer is",
        "therefore the answer",
        "thus the answer",
        "hence the answer",
        "so the answer",
    ]
    return any(x in low for x in cues)


def extract_last_boxed_content(text: str) -> str:
    if not text:
        return ""
    matches = re.findall(r"\\boxed\s*\{([\s\S]*?)\}", text)
    if matches:
        return matches[-1].strip()
    return ""


def extract_proxy_final_answer(existing_cot: str) -> str:
    text = normalize_text(existing_cot)
    boxed = extract_last_boxed_content(text)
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


def split_steps_coarse(text: str, max_steps: int = 14, min_words_per_step: int = 18, max_words_per_step: int = 90) -> List[str]:
    """
    比之前那版更粗的 step split：
    - 优先按原始换行切；
    - 不随便按句子切太碎；
    - 过短 step 会合并；
    - 如果 step 太多，继续合并到 max_steps 附近。
    """
    text = normalize_text(text)
    if not text:
        return []

    # 1. 优先使用原始换行
    lines = [x.strip() for x in text.split("\n") if x.strip()]

    # 2. 如果原文本没有明显换行，再按 Step/编号切
    if len(lines) < 4:
        parts = re.split(r"(?=(?:^|\s)(?:Step\s*\d+[:.]|\d+[.)]))", text)
        parts = [x.strip() for x in parts if x.strip()]
        if len(parts) >= 4:
            lines = parts

    # 3. 如果仍然太少，再按较强句子边界切，但不切太碎
    if len(lines) < 4:
        sents = re.split(r"(?<=[.!?。])\s+", text)
        sents = [x.strip() for x in sents if x.strip()]
        lines = sents if sents else [text]

    # 4. 合并太短 step
    merged = []
    buf = ""
    for s in lines:
        if not buf:
            buf = s
            continue

        if word_count(buf) < min_words_per_step and not is_final_answer_step(buf):
            buf = normalize_text(buf + " " + s)
        else:
            merged.append(buf)
            buf = s

    if buf:
        merged.append(buf)

    # 5. 过长 step 可以轻微拆，但不要拆得太碎
    semi = []
    for s in merged:
        wc = word_count(s)
        if wc <= max_words_per_step:
            semi.append(s)
        else:
            # 只按分号/therefore 等强边界尝试拆一次
            pieces = re.split(r"(?<=[;])\s+|(?=\b(?:Therefore|Thus|Hence|So)\b)", s)
            pieces = [p.strip() for p in pieces if p.strip()]
            if len(pieces) >= 2:
                buf = ""
                for p in pieces:
                    if not buf:
                        buf = p
                    elif word_count(buf) < min_words_per_step:
                        buf = normalize_text(buf + " " + p)
                    else:
                        semi.append(buf)
                        buf = p
                if buf:
                    semi.append(buf)
            else:
                semi.append(s)

    steps = semi

    # 6. 如果 step 数太多，按相邻合并压到 max_steps
    while len(steps) > max_steps:
        # 优先合并最短的相邻 pair，但不合并最后答案 step
        best_i = None
        best_score = None
        for i in range(len(steps) - 1):
            if is_final_answer_step(steps[i]) or is_final_answer_step(steps[i + 1]):
                continue
            score = word_count(steps[i]) + word_count(steps[i + 1])
            if best_score is None or score < best_score:
                best_score = score
                best_i = i

        if best_i is None:
            break

        steps = steps[:best_i] + [normalize_text(steps[best_i] + " " + steps[best_i + 1])] + steps[best_i + 2:]

    return [s for s in steps if normalize_text(s)]


# -----------------------------
# Student scorer
# -----------------------------
def get_student(model_path: str, device: str, dtype: str, max_source_len: int, max_target_len: int) -> StudentScorer:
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


def safe_float(x, default: float = 0.0) -> float:
    try:
        v = float(x)
        if math.isnan(v) or math.isinf(v):
            return default
        return v
    except Exception:
        return default


def v3_like_score(step: str, idx: int, n_steps: int) -> float:
    wc = word_count(step)
    anchors = count_math_anchors(step)
    low = step.lower()

    score = 0.0
    score += min(wc / 45.0, 2.0)
    if anchors >= 3:
        score += 0.8
    if "=" in step:
        score += 0.4
    if any(x in low for x in ["therefore", "thus", "hence", "so", "it follows"]):
        score += 0.45
    if any(x in low for x in ["obviously", "clearly", "directly", "immediately"]):
        score += 0.8

    # 中间偏后更重要，但不要选最后答案
    score += 0.55 * (idx / max(1, n_steps - 1))

    if idx >= n_steps - 2:
        score -= 2.0
    if is_final_answer_step(step):
        score -= 3.0

    return score


def choose_targets_student_signal(
    student: StudentScorer,
    question: str,
    steps: List[str],
    proxy_answer: str,
    topk: int = 2,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    n = len(steps)
    if n == 0:
        return [], {"reason": "empty_steps"}

    try:
        with STUDENT_LOCK:
            infos = analyze_steps_with_student(student, question, steps, proxy_answer, cons_samples=0)
    except Exception as e:
        infos = []
        debug = {"student_error": str(e)}
    else:
        debug = {"student_error": ""}

    scored = []
    for i, s in enumerate(steps):
        if i >= n - 1:
            continue
        if is_final_answer_step(s):
            continue

        info = infos[i] if i < len(infos) else {}

        step_ppl = safe_float(info.get("step_ppl", 1.0), 1.0)
        step_entropy = safe_float(info.get("step_entropy", 0.0), 0.0)
        step_margin = safe_float(info.get("step_margin", 0.0), 0.0)
        delta_ans_ppl = safe_float(info.get("delta_ans_ppl", 0.0), 0.0)
        jump_score = safe_float(info.get("jump_score", 0.0), 0.0)

        student_risk = (
            0.42 * math.log(max(1.0, step_ppl))
            + 0.32 * step_entropy
            + 0.38 * max(0.0, delta_ans_ppl)
            + 0.20 * jump_score
            - 0.12 * step_margin
        )

        heur = v3_like_score(s, i, n)

        # 关键：student signal 为主，heuristic 为辅
        final_score = 1.00 * student_risk + 0.55 * heur

        scored.append({
            "idx": i,
            "score": float(final_score),
            "student_risk": float(student_risk),
            "heur": float(heur),
            "step_info": info,
            "step_preview": s[:180],
        })

    scored.sort(key=lambda x: x["score"], reverse=True)

    if not scored:
        idx = max(0, n - 3)
        scored = [{
            "idx": idx,
            "score": 0.0,
            "student_risk": 0.0,
            "heur": 0.0,
            "step_info": {},
            "step_preview": steps[idx][:180],
        }]

    debug.update({
        "proxy_answer": proxy_answer,
        "num_steps": n,
        "all_scores_preview": scored[: min(len(scored), 5)],
    })

    return scored[: max(1, topk)], debug


# -----------------------------
# Prompt / parsing
# -----------------------------
def build_feedback(target: Dict[str, Any]) -> str:
    info = target.get("step_info", {}) or {}
    return (
        f"- student_risk={safe_float(target.get('student_risk', 0.0), 0.0):.4f}\n"
        f"- step_ppl={safe_float(info.get('step_ppl', 0.0), 0.0):.4f}\n"
        f"- step_entropy={safe_float(info.get('step_entropy', 0.0), 0.0):.4f}\n"
        f"- step_margin={safe_float(info.get('step_margin', 0.0), 0.0):.4f}\n"
        f"- delta_ans_ppl={safe_float(info.get('delta_ans_ppl', 0.0), 0.0):.4f}\n"
        f"- jump_score={safe_float(info.get('jump_score', 0.0), 0.0):.4f}\n"
        "Interpretation: the 1.5B student model may have difficulty following or predicting this local step. "
        "Make this step easier to learn, but keep the edit local."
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
You are repairing ONE local reasoning step in an existing math chain-of-thought.

The target step was selected by a 1.5B student model as difficult to learn.
Your job is NOT to rewrite the whole solution.
Your job is to propose small local teaching edits.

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

Student-side difficulty signals:
{feedback}

Return JSON only with exactly these four string fields:
{{
  "bridge_insert": "...",
  "step_split": "...",
  "var_clarify": "...",
  "local_simplify": "..."
}}

Field meanings:
- bridge_insert: one short bridge step to insert AFTER the target step.
- step_split: rewrite the target step as 2 short steps, separated by " || ".
- var_clarify: one clarified replacement for the target step, mainly clarifying variables/references.
- local_simplify: one simplified replacement for the target step, preserving the same math.

Rules:
- Every field must be a real candidate, not empty.
- Do not output the whole solution.
- Do not edit unrelated steps.
- Do not edit the final answer sentence.
- Do not mention boxed answer unless it is already in the target step.
- Keep equations, numbers, substitutions, and variables.
- Keep each candidate short and local.
- No markdown fences.
""".strip()


def teacher_generate(prompt: str, model: str, fallback_model: str, temperature: float, top_p: float, max_tokens: int, retries: int = 3) -> str:
    last_err = None
    models = [model]
    if fallback_model and fallback_model != model:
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
                    return out
            except Exception as e:
                last_err = e
        time.sleep(1.0 * (k + 1))

    if last_err is not None:
        raise last_err
    return ""


def clip_words(text: str, max_words: int) -> str:
    text = normalize_text(text)
    ws = re.findall(r"\S+", text)
    if len(ws) <= max_words:
        return text
    return " ".join(ws[:max_words]).strip()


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
        val = normalize_text(str(obj.get(typ, "") or ""))
        if not val:
            continue

        if typ == "step_split":
            parts = [normalize_text(x) for x in val.split("||")]
            parts = [clip_words(x, 34) for x in parts if x.strip()]
            if len(parts) >= 2:
                out.append({"type": typ, "new_steps": parts[:2]})
        else:
            one = clip_words(val, 38)
            if one:
                out.append({"type": typ, "new_steps": [one]})

    return out


# -----------------------------
# Apply / gate / score
# -----------------------------
def apply_candidate(base_steps: List[str], target_idx: int, cand: Dict[str, Any], max_total_steps: int) -> List[str]:
    typ = cand["type"]
    new_units = [normalize_text(x) for x in cand.get("new_steps", []) if normalize_text(x)]
    if not new_units:
        return base_steps[:]

    if typ == "bridge_insert":
        out = base_steps[:target_idx + 1] + new_units + base_steps[target_idx + 1:]
    else:
        out = base_steps[:target_idx] + new_units + base_steps[target_idx + 1:]

    # 保护最后答案区域
    if len(base_steps) >= 1 and len(out) >= 1:
        out[-1] = base_steps[-1]
    if len(base_steps) >= 2 and len(out) >= 2:
        out[-2] = base_steps[-2]

    if len(out) > max_total_steps:
        return base_steps[:]

    return out


def quality_gate(base_steps: List[str], edited_steps: List[str], target_idx: int, cand: Dict[str, Any], max_total_steps: int) -> Tuple[bool, str]:
    base_text = join_steps(base_steps)
    new_text = join_steps(edited_steps)
    local_text = join_steps(cand.get("new_steps", []))

    if not new_text.strip():
        return False, "blank"
    if len(edited_steps) > max_total_steps:
        return False, "too_many_steps"

    base_words = word_count(base_text)
    new_words = word_count(new_text)
    local_words = word_count(local_text)

    # 防止整体膨胀
    if new_words > max(int(base_words * 1.13), base_words + 42):
        return False, "too_long"

    # 防止局部候选太长
    if local_words > 42:
        return False, "local_too_long"

    # 防止极短无意义候选
    if local_words < 3:
        return False, "local_too_short"

    # boxed 不允许丢
    if has_boxed(base_text) and not has_boxed(new_text):
        return False, "lost_boxed"

    # 数学锚点不能掉太多
    base_anchor = count_math_anchors(base_text)
    new_anchor = count_math_anchors(new_text)
    if base_anchor >= 4 and new_anchor < int(base_anchor * 0.65):
        return False, "lost_math_anchor_global"

    # 局部 replacement 应保留部分锚点；bridge 可以稍微放宽
    overlap = local_anchor_overlap(base_steps[target_idx], local_text)
    if cand.get("type") != "bridge_insert" and overlap < 0.08:
        return False, "anchor_overlap_low"

    # 不允许候选自己像完整答案
    if "Step 1" in local_text or "<|im_start|>" in local_text or "Question:" in local_text:
        return False, "looks_like_full_solution"

    return True, "ok"


def cheap_candidate_score(base_steps: List[str], target_idx: int, cand: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
    orig = base_steps[target_idx]
    local = join_steps(cand.get("new_steps", []))
    typ = cand.get("type", "")

    overlap = local_anchor_overlap(orig, local)
    has_math = bool(re.search(r"-?\d|=|\\[A-Za-z]+", local))
    type_bonus = TYPE_BONUS.get(typ, 0.0)

    orig_words = set(re.findall(r"[A-Za-z]+", orig.lower()))
    new_words = set(re.findall(r"[A-Za-z]+", local.lower()))
    novelty = len(new_words - orig_words)

    # 惩罚完全复制 target step
    same_penalty = 0.35 if normalize_text(orig) == normalize_text(local) else 0.0

    score = (
        0.55 * overlap
        + 0.30 * (1.0 if has_math else 0.0)
        + 0.45 * type_bonus
        + 0.08 * min(novelty, 3)
        - same_penalty
    )

    return float(score), {
        "overlap": float(overlap),
        "has_math": bool(has_math),
        "type_bonus": float(type_bonus),
        "novelty": int(novelty),
        "same_penalty": float(same_penalty),
    }


def accept_candidate(cand_type: str, score: float, cand_steps: List[str]) -> bool:
    local = join_steps(cand_steps)
    has_anchor = bool(re.search(r"-?\d|=|\\[A-Za-z]+", local))

    if cand_type == "bridge_insert":
        return score >= 0.54 and has_anchor
    if cand_type == "step_split":
        return score >= 0.52 and len(cand_steps) == 2
    if cand_type == "var_clarify":
        return score >= 0.50
    if cand_type == "local_simplify":
        return score >= 0.50
    return score >= 0.55


# -----------------------------
# Build output
# -----------------------------
def build_train_record(item: Dict, fixed_cot: str, debug_info: Dict) -> Dict:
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
    max_total_steps: int,
    split_max_steps: int,
) -> Dict:
    question = str(item.get("question", "")).strip()
    existing_cot = extract_existing_cot(item)

    if not question or not existing_cot:
        raise ValueError("missing question or existing cot")

    base_steps = split_steps_coarse(existing_cot, max_steps=split_max_steps)
    if len(base_steps) < 3:
        raise ValueError("too_few_steps")

    proxy_answer = extract_proxy_final_answer(existing_cot)

    student = get_student(
        student_model_path,
        student_device,
        student_dtype,
        student_max_source_len,
        student_max_target_len,
    )

    targets, select_debug = choose_targets_student_signal(
        student=student,
        question=question,
        steps=base_steps,
        proxy_answer=proxy_answer,
        topk=target_topk,
    )

    valid = []
    eval_infos = []

    for target in targets:
        target_idx = int(target["idx"])
        feedback = build_feedback(target)
        prompt = build_prompt(question, base_steps, target_idx, feedback)

        raw = teacher_generate(
            prompt=prompt,
            model=model,
            fallback_model=fallback_model,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
        )

        cands = parse_candidates_json(raw)

        eval_infos.append({
            "target_idx": target_idx,
            "target_1based": target_idx + 1,
            "target_score": float(target.get("score", 0.0)),
            "student_risk": float(target.get("student_risk", 0.0)),
            "heur": float(target.get("heur", 0.0)),
            "raw_preview": raw[:260],
            "num_candidates": len(cands),
        })

        for cand in cands:
            edited_steps = apply_candidate(base_steps, target_idx, cand, max_total_steps)
            changed = join_steps(edited_steps) != join_steps(base_steps)

            ok, gate_reason = quality_gate(base_steps, edited_steps, target_idx, cand, max_total_steps)
            if not ok:
                eval_infos.append({
                    "target_idx": target_idx,
                    "cand_type": cand.get("type"),
                    "cand_steps": cand.get("new_steps", []),
                    "gate": gate_reason,
                    "accepted": False,
                })
                continue

            score, meta = cheap_candidate_score(base_steps, target_idx, cand)
            accepted = changed and accept_candidate(cand.get("type", ""), score, cand.get("new_steps", []))

            eval_infos.append({
                "target_idx": target_idx,
                "cand_type": cand.get("type"),
                "cand_steps": cand.get("new_steps", []),
                "cheap_score": score,
                "changed": changed,
                "gate": "ok",
                "accepted": accepted,
                **meta,
            })

            if accepted:
                valid.append((score, cand, edited_steps, meta, target_idx))

    if valid:
        valid.sort(key=lambda x: x[0], reverse=True)
        best_score, best_cand, best_steps, best_meta, chosen_target_idx = valid[0]
        fixed_cot = join_steps(best_steps)
        changed = True
        reason = "best_valid_local_candidate"
        chosen_type = best_cand["type"]
        chosen_steps = best_cand.get("new_steps", [])
        final_n_steps = len(best_steps)
    else:
        fixed_cot = join_steps(base_steps)
        changed = False
        reason = "no_valid_candidate_keep_original"
        chosen_type = "keep"
        chosen_steps = []
        best_score = 0.0
        best_meta = {}
        chosen_target_idx = int(targets[0]["idx"]) if targets else -1
        final_n_steps = len(base_steps)

    debug = {
        "version": "v8_student_signal_minfix",
        "requested_fix_model": model,
        "fallback_model": fallback_model,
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
        "final_n_steps": final_n_steps,
        "base_words": word_count(join_steps(base_steps)),
        "final_words": word_count(fixed_cot),
        "target_select_debug": select_debug,
        "candidate_eval_infos": eval_infos,
    }

    return build_train_record(item, fixed_cot, debug)


# -----------------------------
# CLI
# -----------------------------
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input_jsonl", type=str, default="/data/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_final.jsonl")
    parser.add_argument("--output_jsonl", type=str, default="/data/xzh/gap_repro/data/srft_openr1_math_46k_fixed500_gpt4omini_cot_v8_student_signal_minfix.jsonl")
    parser.add_argument("--max_samples", type=int, default=500)

    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--fallback_model", type=str, default="")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_tokens", type=int, default=450)

    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--flush_every", type=int, default=10)

    parser.add_argument("--student_model_path", type=str, default="/data/xzh/models/Qwen2.5-Math-1.5B")
    parser.add_argument("--student_device", type=str, default="cuda")
    parser.add_argument("--student_dtype", type=str, default="float16")
    parser.add_argument("--student_max_source_len", type=int, default=1024)
    parser.add_argument("--student_max_target_len", type=int, default=128)

    parser.add_argument("--target_topk", type=int, default=2)
    parser.add_argument("--max_total_steps", type=int, default=18)
    parser.add_argument("--split_max_steps", type=int, default=12)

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

    buffer: List[Dict] = []
    changed_counter = 0
    reason_counter = Counter()
    cand_counter = Counter()
    step_counter = []

    def flush():
        nonlocal buffer
        if buffer:
            append_jsonl(args.output_jsonl, buffer)
            buffer = []

    # 学生模型占 GPU，默认建议 num_workers=1，避免多线程同时打 student 分数炸显存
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
                args.max_total_steps,
                args.split_max_steps,
            )
            futures[fut] = item

        pbar = tqdm(total=len(pending), desc="Local step fix v8 student-signal-minfix", dynamic_ncols=True)

        for fut in as_completed(futures):
            item = futures[fut]
            sid = str(item.get("sample_id", "")).strip()
            try:
                out = fut.result()
                dbg = out.get("fix_debug", {})
                if dbg.get("changed", False):
                    changed_counter += 1
                reason_counter[str(dbg.get("reason", ""))] += 1
                cand_counter[str(dbg.get("chosen_candidate_type", "keep"))] += 1
                step_counter.append(int(dbg.get("base_n_steps", 0)))

                buffer.append(out)
                if len(buffer) >= args.flush_every:
                    flush()

                pbar.set_postfix_str(
                    f"changed={changed_counter}, type={dbg.get('chosen_candidate_type')}, "
                    f"steps={dbg.get('base_n_steps')}->{dbg.get('final_n_steps')}"
                )
            except Exception as e:
                print(f"[ERROR] sample_id={sid} failed: {e}")

            pbar.update(1)

        pbar.close()

    flush()

    total_done = len(pending)
    changed_ratio = changed_counter / total_done if total_done > 0 else 0.0

    print("=" * 100)
    print(f"changed={changed_counter}/{total_done} ({changed_ratio:.4f})")
    print("candidate_types=", dict(cand_counter))
    print("reasons=", dict(reason_counter))
    if step_counter:
        print(f"avg_base_steps={sum(step_counter) / len(step_counter):.2f}")
        print(f"max_base_steps={max(step_counter)}")
    print(f"Done. Saved to: {args.output_jsonl}")
    print("=" * 100)


if __name__ == "__main__":
    main()