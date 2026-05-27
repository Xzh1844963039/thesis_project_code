#gap_repro/fix_existing_cot_local_step_v8_student_signal_minfix_safe_softgate.py
# /data/xzh/gap_repro/fix_existing_cot_local_step_v8_student_signal_minfix_safe_softgate.py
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

CAND_TYPES = ["step_split", "bridge_insert", "var_clarify", "local_simplify"]

TYPE_BONUS = {
    "step_split": 0.30,
    "bridge_insert": 0.20,
    "var_clarify": 0.28,
    "local_simplify": 0.26,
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
    with open(path, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


# -----------------------------
# Text utils
# -----------------------------
def normalize_text(s: str) -> str:
    s = (s or "").replace("\r", "\n").strip()
    s = re.sub(r"\n{3,}", "\n\n", s)
    s = re.sub(r"[ \t]+\n", "\n", s)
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


def split_steps(text: str) -> List[str]:
    text = normalize_text(text)
    if not text:
        return []

    lines = [x.strip() for x in text.split("\n") if x.strip()]
    if len(lines) >= 4:
        return lines

    parts = re.split(r"(?=(?:^|\s)(?:Step\s*\d+[:.]|\d+[.)]))", text)
    parts = [x.strip() for x in parts if x.strip()]
    if len(parts) >= 4:
        return parts

    sents = re.split(r"(?<=[\.\!\?。])\s+", text)
    sents = [x.strip() for x in sents if x.strip()]
    return sents if sents else [text]


def join_steps(steps: List[str]) -> str:
    return "\n".join([normalize_text(str(x)) for x in steps if normalize_text(str(x))]).strip()


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text or ""))


def count_math_anchors(text: str) -> int:
    if not text:
        return 0
    score = 0
    score += len(re.findall(r"\\[A-Za-z]+", text))
    score += len(re.findall(r"-?\d+(?:\.\d+)?", text))
    score += text.count("=")
    score += len(re.findall(r"\b[a-zA-Z]\b", text))
    return score


def has_boxed(text: str) -> bool:
    return bool(re.search(r"\\boxed\s*\{", text or ""))


def extract_last_boxed(text: str) -> str:
    if not text:
        return ""
    ms = re.findall(r"\\boxed\s*\{([\s\S]*?)\}", text)
    return ms[-1].strip() if ms else ""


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
    if nums:
        return nums[-1].strip()

    return ""


def is_answer_or_tail_step(step: str) -> bool:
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
        "we get the answer",
        "the final result is",
    ]
    return any(x in low for x in cues)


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


def latex_balance_ok(text: str) -> bool:
    if not text:
        return False

    pairs = [
        (r"\[", r"\]"),
        (r"\(", r"\)"),
    ]
    for left, right in pairs:
        if len(re.findall(re.escape(left), text)) != len(re.findall(re.escape(right), text)):
            return False

    # 粗略检查大括号，允许原文本本身有少量复杂情况，但候选不能明显不平衡
    if text.count("{") != text.count("}"):
        return False

    return True


def looks_truncated(text: str) -> bool:
    t = normalize_text(text)
    if not t:
        return True

    bad_endings = [
        "\\frac",
        "\\sqrt",
        "\\left",
        "\\right",
        "\\ln(",
        "\\log(",
        "+",
        "-",
        "=",
        "\\",
        "(",
        "[",
        "{",
    ]
    if any(t.endswith(x) for x in bad_endings):
        return True

    if re.search(r"\\ln\s*\([^)]*$", t):
        return True
    if re.search(r"\\log\s*\([^)]*$", t):
        return True
    if re.search(r"\b(and|or|because|since|where|with|then|so|thus)\s*$", t, flags=re.I):
        return True

    return False


def looks_like_fragment(text: str) -> bool:
    t = normalize_text(text)
    low = t.lower()

    if not t:
        return True

    # 例如坏例子里的 “0: 1 option (0)” 这种机械残片
    if re.match(r"^\d+\s*:\s*", t):
        return True

    # markdown 标题不适合作为局部 step
    if t.startswith("#") or t.startswith("###"):
        return True

    # 纯列表头、纯说明词，不是推理
    bad_phrases = [
        "real candidate",
        "not empty",
        "no markdown",
        "same as above",
        "none",
        "n/a",
    ]
    if any(x in low for x in bad_phrases):
        return True

    # 太短且没有数学锚点，一般没有信息量
    if word_count(t) <= 3 and count_math_anchors(t) == 0:
        return True

    return False


def has_obvious_duplicate_neighbor(steps: List[str]) -> bool:
    cleaned = [re.sub(r"\s+", " ", x.strip().lower()) for x in steps if x.strip()]
    for a, b in zip(cleaned, cleaned[1:]):
        if a == b:
            return True
        # 一句几乎包含另一句，也可能是重复
        if len(a) > 40 and len(b) > 40:
            short, long = sorted([a, b], key=len)
            if short in long and len(short) / max(1, len(long)) > 0.75:
                return True
    return False


# -----------------------------
# Student scorer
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

    score = 0.0
    score += min(words / 40.0, 2.5)

    if anchors >= 3:
        score += 1.0
    if "=" in step:
        score += 0.6

    if any(x in low for x in ["therefore", "thus", "hence", "so", "it follows"]):
        score += 0.7
    if any(x in low for x in ["obviously", "clearly", "directly", "immediately"]):
        score += 0.9

    # 中后段略加分，但尾部答案区降权
    pos = idx / max(1, n_steps - 1)
    score += 0.55 * pos

    # soft tail penalty：不是硬禁止，但避免优先改答案尾部
    if idx >= n_steps - 1:
        score -= 3.0
    elif idx >= n_steps - 2:
        score -= 2.0
    elif idx >= n_steps - 3:
        score -= 0.8

    if is_answer_or_tail_step(step):
        score -= 4.0

    return score


def choose_targets(
    student: StudentScorer,
    question: str,
    steps: List[str],
    proxy_answer: str,
    topk: int,
) -> List[Dict[str, Any]]:
    n = len(steps)

    if n <= 0:
        return []

    try:
        with STUDENT_LOCK:
            infos = analyze_steps_with_student(
                student,
                question,
                steps,
                proxy_answer,
                cons_samples=0,
            )
    except Exception as e:
        infos = [{} for _ in steps]

    if not infos or len(infos) != len(steps):
        infos = [{} for _ in steps]

    candidates = []
    for i, s in enumerate(steps):
        if is_answer_or_tail_step(s):
            continue

        info = infos[i] if i < len(infos) else {}
        heur = v3_like_score(s, i, n)

        delta = max(0.0, safe_float(info.get("delta_ans_ppl", 0.0), 0.0))
        ent = max(0.0, safe_float(info.get("step_entropy", 0.0), 0.0))
        jump = max(0.0, safe_float(info.get("jump_score", 0.0), 0.0))
        margin = safe_float(info.get("step_margin", 0.0), 0.0)

        student_signal = 0.75 * delta + 0.25 * ent + 0.20 * jump - 0.10 * margin

        score = 0.70 * heur + 0.75 * student_signal

        candidates.append({
            "idx": i,
            "score": score,
            "heur": heur,
            "student_signal": student_signal,
            "step_info": info,
        })

    candidates.sort(key=lambda x: x["score"], reverse=True)

    if candidates:
        return candidates[:max(1, topk)]

    # 如果全被过滤，就保守选择非答案的靠中间 step；没有就后面 keep
    fallback = []
    for i, s in enumerate(steps):
        if not is_answer_or_tail_step(s):
            fallback.append({
                "idx": i,
                "score": 0.0,
                "heur": 0.0,
                "student_signal": 0.0,
                "step_info": {},
            })
    return fallback[:1]


# -----------------------------
# Teacher prompt
# -----------------------------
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

    prev_text = "\n".join([
        f"Step {i + 1}: {steps[i]}"
        for i in range(max(0, target_idx - 2), target_idx)
    ])
    next_text = "\n".join([
        f"Step {i + 1}: {steps[i]}"
        for i in range(target_idx + 1, min(len(steps), target_idx + 3))
    ])

    if not prev_text.strip():
        prev_text = "(empty)"
    if not next_text.strip():
        next_text = "(empty)"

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
- step_split: split the target step into 2 short steps using " || " between them.
- bridge_insert: one short bridge step to insert AFTER the target step.
- var_clarify: one concise replacement for the target step that clarifies variables or substitutions.
- local_simplify: one concise replacement for the target step that makes the reasoning easier to follow.

Rules:
- Every field should be a real candidate, but keep each candidate local and concise.
- Do not rewrite the whole solution.
- Do not edit or mention the final boxed answer.
- Do not add a new final answer.
- Preserve equations, numbers, variables, and mathematical meaning.
- Avoid markdown headings.
- Avoid incomplete LaTeX.
- The output must be valid JSON only.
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
    models = [model]
    if fallback_model and fallback_model.strip() and fallback_model != model:
        models.append(fallback_model)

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

    if last_err:
        raise last_err
    return "", model


def clean_candidate_text(s: str) -> str:
    s = normalize_text(str(s or ""))
    s = re.sub(r"^Step\s*\d+\s*[:：.]\s*", "", s, flags=re.I).strip()
    s = re.sub(r"^\d+[.)]\s*", "", s).strip()
    s = re.sub(r"\s+", " ", s).strip()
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
                out.append({
                    "type": typ,
                    "new_steps": parts[:2],
                })
        else:
            one = clean_candidate_text(val)
            if one:
                out.append({
                    "type": typ,
                    "new_steps": [one],
                })

    return out


# -----------------------------
# Apply / gate / score
# -----------------------------
def apply_candidate(
    base_steps: List[str],
    target_idx: int,
    cand: Dict[str, Any],
    max_total_steps: int,
) -> List[str]:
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

    if len(out) > max_total_steps:
        return base_steps[:]

    return out


def local_candidate_gate(
    base_steps: List[str],
    target_idx: int,
    cand: Dict[str, Any],
) -> Tuple[bool, str]:
    typ = cand.get("type", "")
    new_steps = cand.get("new_steps", [])
    local_text = join_steps(new_steps)
    target_step = base_steps[target_idx]

    if not new_steps or not local_text:
        return False, "empty_candidate"

    if is_answer_or_tail_step(target_step):
        return False, "target_is_answer_tail"

    if any(is_answer_or_tail_step(x) for x in new_steps):
        return False, "candidate_mentions_answer_tail"

    if not latex_balance_ok(local_text):
        return False, "bad_latex_balance"

    if looks_truncated(local_text):
        return False, "looks_truncated"

    if any(looks_like_fragment(x) for x in new_steps):
        return False, "looks_like_fragment"

    local_words = word_count(local_text)
    if typ == "step_split":
        if len(new_steps) != 2:
            return False, "bad_step_split_count"
        if any(word_count(x) < 4 for x in new_steps):
            return False, "split_part_too_short"
        if local_words > 70:
            return False, "split_too_long"
    else:
        if local_words < 5:
            return False, "candidate_too_short"
        if local_words > 55:
            return False, "candidate_too_long"

    # 候选和原 step 至少要有一点关系；但不要求特别高，避免又变成全 keep
    overlap = local_anchor_overlap(target_step, local_text)
    has_math = bool(re.search(r"-?\d|=|\\[A-Za-z]+|\b[a-zA-Z]\b", local_text))
    if overlap < 0.03 and not has_math:
        return False, "anchor_too_low"

    # bridge_insert 如果下一步已经是答案尾部，风险较高
    if typ == "bridge_insert":
        if target_idx + 1 < len(base_steps) and is_answer_or_tail_step(base_steps[target_idx + 1]):
            return False, "insert_before_answer_tail"

    return True, "ok"


def global_edit_gate(
    base_steps: List[str],
    edited_steps: List[str],
    max_total_steps: int,
) -> Tuple[bool, str]:
    base_text = join_steps(base_steps)
    new_text = join_steps(edited_steps)

    if not new_text:
        return False, "blank_final"

    if new_text == base_text:
        return False, "unchanged"

    if len(edited_steps) > max_total_steps:
        return False, "too_many_steps"

    if not latex_balance_ok(new_text):
        return False, "final_bad_latex_balance"

    if has_boxed(base_text) and not has_boxed(new_text):
        return False, "lost_boxed"

    bw = max(1, word_count(base_text))
    nw = word_count(new_text)
    ratio = nw / bw

    # soft gate：比上一版宽一些，但仍防止大幅截断或膨胀
    if ratio < 0.86:
        return False, "too_short_global"
    if ratio > 1.18:
        return False, "too_long_global"

    if has_obvious_duplicate_neighbor(edited_steps):
        return False, "duplicate_neighbor"

    return True, "ok"


def cheap_candidate_score(
    base_steps: List[str],
    target_idx: int,
    cand: Dict[str, Any],
    target_score: float,
) -> Tuple[float, Dict[str, Any]]:
    typ = cand.get("type", "")
    new_steps = cand.get("new_steps", [])
    orig_step = base_steps[target_idx]
    local_text = join_steps(new_steps)

    overlap = local_anchor_overlap(orig_step, local_text)
    overlap_score = min(1.0, overlap)

    orig_words = max(1, word_count(orig_step))
    local_words = max(1, word_count(local_text))
    length_ratio = local_words / orig_words

    # 太接近 1 不一定最好；局部解释允许略长或略短
    length_score = 1.0 - min(1.0, abs(length_ratio - 1.0))
    if typ == "bridge_insert":
        length_score = 0.75 if 5 <= local_words <= 35 else 0.35

    type_bonus = TYPE_BONUS.get(typ, 0.0)

    has_equation = 1.0 if ("=" in local_text or re.search(r"\\[A-Za-z]+", local_text)) else 0.0

    score = (
        0.42 * overlap_score
        + 0.22 * length_score
        + 0.20 * type_bonus
        + 0.10 * has_equation
        + 0.06 * min(1.0, max(0.0, target_score) / 5.0)
    )

    meta = {
        "overlap_score": overlap_score,
        "length_ratio_local": length_ratio,
        "length_score": length_score,
        "type_bonus": type_bonus,
        "has_equation": bool(has_equation),
        "target_score": target_score,
    }
    return score, meta


def accept_candidate(cand_type: str, score: float) -> bool:
    # soft threshold，不要太严
    if cand_type == "bridge_insert":
        return score >= 0.34
    if cand_type == "step_split":
        return score >= 0.36
    if cand_type == "var_clarify":
        return score >= 0.34
    if cand_type == "local_simplify":
        return score >= 0.34
    return score >= 0.36


def build_train_record(
    item: Dict,
    question: str,
    fixed_cot: str,
    debug_info: Dict,
) -> Dict:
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


def keep_record(
    item: Dict,
    question: str,
    existing_cot: str,
    reason: str,
    extra_debug: Optional[Dict] = None,
) -> Dict:
    steps = split_steps(existing_cot)
    debug = {
        "version": "v8_student_signal_minfix_safe_softgate",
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

    base_steps = split_steps(existing_cot)

    # 关键修复：太少 step 不报错，直接 keep
    if len(base_steps) < 3:
        return keep_record(item, question, existing_cot, "too_few_steps_keep_original")

    # 避免超长切分导致 target 选择和 prompt 失控，只用于选择/编辑，不截断最终原文
    if split_max_steps > 0 and len(base_steps) > split_max_steps:
        # 保留前 split_max_steps-1 步 + 最后一步，避免丢 final answer
        working_steps = base_steps[:split_max_steps - 1] + [base_steps[-1]]
    else:
        working_steps = base_steps[:]

    proxy_answer = extract_proxy_answer(item, existing_cot)

    try:
        student = get_student(
            student_model_path,
            student_device,
            student_dtype,
            student_max_source_len,
            student_max_target_len,
        )
    except Exception as e:
        return keep_record(
            item,
            question,
            existing_cot,
            "student_load_failed_keep_original",
            {"error": str(e)[:500]},
        )

    targets = choose_targets(
        student=student,
        question=question,
        steps=working_steps,
        proxy_answer=proxy_answer,
        topk=target_topk,
    )

    if not targets:
        return keep_record(item, question, existing_cot, "no_safe_target_keep_original")

    all_eval_infos = []
    valid = []

    for target in targets:
        target_idx = int(target["idx"])

        if target_idx < 0 or target_idx >= len(working_steps):
            continue

        if is_answer_or_tail_step(working_steps[target_idx]):
            all_eval_infos.append({
                "target_idx": target_idx,
                "target_1based": target_idx + 1,
                "skip_reason": "target_is_answer_tail",
            })
            continue

        prompt = build_prompt(
            question=question,
            steps=working_steps,
            target_idx=target_idx,
            feedback=build_feedback(target),
        )

        try:
            raw, actual_model = teacher_generate(
                prompt=prompt,
                model=model,
                fallback_model=fallback_model,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                retries=3,
            )
        except Exception as e:
            all_eval_infos.append({
                "target_idx": target_idx,
                "target_1based": target_idx + 1,
                "teacher_error": str(e)[:500],
            })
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

            edited_working_steps = apply_candidate(
                working_steps,
                target_idx,
                cand,
                max_total_steps=max_total_steps,
            )

            global_ok, global_reason = global_edit_gate(
                working_steps,
                edited_working_steps,
                max_total_steps=max_total_steps,
            )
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

            score, meta = cheap_candidate_score(
                working_steps,
                target_idx,
                cand,
                target_score=float(target.get("score", 0.0)),
            )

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
                valid.append((score, cand, edited_working_steps, meta, target_idx))

    if not valid:
        return keep_record(
            item,
            question,
            existing_cot,
            "no_valid_candidate_keep_original",
            {
                "version": "v8_student_signal_minfix_safe_softgate",
                "candidate_eval_infos": all_eval_infos,
                "base_n_steps": len(working_steps),
                "final_n_steps": len(working_steps),
                "base_words": word_count(join_steps(working_steps)),
                "final_words": word_count(join_steps(working_steps)),
            },
        )

    valid.sort(key=lambda x: x[0], reverse=True)
    best_score, best_cand, best_steps, best_meta, chosen_target_idx = valid[0]

    fixed_cot = join_steps(best_steps)

    debug = {
        "version": "v8_student_signal_minfix_safe_softgate",
        "changed": True,
        "fallback": False,
        "reason": "best_valid_safe_softgate_candidate",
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


# -----------------------------
# Main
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
        default="/data/xzh/gap_repro/data/srft_openr1_math_46k_fixed100_gpt4omini_cot_v8_student_signal_minfix_safe_softgate.jsonl",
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

    buffer = []
    changed_counter = 0
    cand_counter = Counter()
    reason_counter = Counter()
    base_steps_list = []

    def flush():
        nonlocal buffer
        if buffer:
            append_jsonl(args.output_jsonl, buffer)
            buffer = []

    # student 模型是全局单例，建议 num_workers=1；这里保留参数但不建议开大
    with ThreadPoolExecutor(max_workers=args.num_workers) as ex:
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

        pbar = tqdm(total=len(pending), desc="Local step fix v8 safe-softgate")
        for fut in as_completed(futures):
            item = futures[fut]
            sid = str(item.get("sample_id", "")).strip()

            try:
                out = fut.result()
            except Exception as e:
                # 最后一层兜底：任何异常都 keep，不丢样本
                q = str(item.get("question", "") or "").strip()
                cot = extract_existing_cot(item)
                out = keep_record(
                    item,
                    q,
                    cot,
                    "unexpected_error_keep_original",
                    {"error": str(e)[:500]},
                )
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