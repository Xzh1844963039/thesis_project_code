#gap_repro/fix_existing_cot_local_step_v6_studentlite.py
import argparse
import json
import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Tuple, Optional

from llm_api import call_llm
from tqdm import tqdm

from src.student_scorer import StudentScorer, StudentCfg
from src.step_metrics import analyze_steps_with_student


SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."

STUDENT = None
STUDENT_LOCK = threading.Lock()


# -----------------------------
# io
# -----------------------------
def load_jsonl(path: str) -> List[Dict]:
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


def append_jsonl(path: str, rows: List[Dict]) -> None:
    if not rows:
        return
    with open(path, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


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
    return "\n".join([x.strip() for x in steps if x.strip()]).strip()


def count_math_anchors(text: str) -> int:
    if not text:
        return 0
    score = 0
    score += len(re.findall(r"\\[A-Za-z]+", text))
    score += len(re.findall(r"-?\d+(?:\.\d+)?", text))
    score += text.count("=")
    return score


def has_boxed(text: str) -> bool:
    return bool(re.search(r"\\boxed\s*\{", text or ""))


def extract_last_boxed(text: str) -> str:
    if not text:
        return ""
    ms = re.findall(r"\\boxed\s*\{([\s\S]*?)\}", text)
    return ms[-1].strip() if ms else ""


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
# v3 heuristic
# -----------------------------
def v3_step_scores(steps: List[str]) -> List[float]:
    if not steps:
        return []

    scores = []
    n = len(steps)
    for i, s in enumerate(steps):
        words = len(re.findall(r"\S+", s))
        anchors = count_math_anchors(s)

        score = 0.0
        score += min(words / 40.0, 2.5)

        if anchors >= 3:
            score += 1.0
        if "=" in s:
            score += 0.6

        low = s.lower()
        if any(x in low for x in ["therefore", "thus", "hence", "so", "it follows"]):
            score += 0.8
        if any(x in low for x in ["obviously", "clearly", "directly", "immediately"]):
            score += 1.0

        pos_bonus = i / max(1, n - 1)
        score += 0.8 * pos_bonus

        scores.append(score)
    return scores


def choose_target_step_v3(steps: List[str]) -> int:
    scores = v3_step_scores(steps)
    if not scores:
        return 0
    return max(range(len(scores)), key=lambda i: scores[i])


# -----------------------------
# student-aware v6 target select
# -----------------------------
def _safe_float(x, default=0.0):
    try:
        v = float(x)
        if math.isnan(v) or math.isinf(v):
            return default
        return v
    except Exception:
        return default


def _minmax(vals: List[float]) -> List[float]:
    if not vals:
        return []
    vals = [_safe_float(v, 0.0) for v in vals]
    mn, mx = min(vals), max(vals)
    if abs(mx - mn) < 1e-12:
        return [0.0 for _ in vals]
    return [(v - mn) / (mx - mn) for v in vals]


def choose_target_step_v6(
    question: str,
    steps: List[str],
    proxy_answer: str,
    *,
    target_w_student: float = 1.0,
    target_w_v3: float = 0.55,
    target_w_key: float = 0.45,
    cons_samples: int = 0,
) -> Tuple[int, Dict]:
    if not steps:
        return 0, {"fallback_to_v3": True, "reason": "empty_steps"}

    if STUDENT is None or not proxy_answer.strip() or len(steps) <= 1:
        idx = choose_target_step_v3(steps)
        return idx, {
            "fallback_to_v3": True,
            "reason": "no_student_or_proxy_answer",
            "target_score": None,
        }

    with STUDENT_LOCK:
        infos = analyze_steps_with_student(
            STUDENT,
            question,
            steps,
            proxy_answer,
            cons_samples=int(cons_samples),
        )

    if not infos or len(infos) != len(steps):
        idx = choose_target_step_v3(steps)
        return idx, {
            "fallback_to_v3": True,
            "reason": "bad_student_infos",
            "target_score": None,
        }

    # 1) student risk
    student_risk_raw = []
    for info in infos:
        step_ppl = _safe_float(info.get("step_ppl", 1.0), 1.0)
        step_entropy = _safe_float(info.get("step_entropy", 0.0), 0.0)
        step_margin = _safe_float(info.get("step_margin", 0.0), 0.0)
        jump_score = _safe_float(info.get("jump_score", 0.0), 0.0)
        token_len = max(1, int(info.get("token_len", 1)))

        risk = (
            0.45 * math.log(max(1.0, step_ppl))
            + 0.35 * step_entropy
            + 0.25 * jump_score
            - 0.15 * step_margin
            + 0.10 * math.log(token_len)
        )
        student_risk_raw.append(risk)

    # 2) keyness
    key_raw = []
    n = len(steps)
    for i, (s, info) in enumerate(zip(steps, infos)):
        delta_ans_ppl = max(0.0, _safe_float(info.get("delta_ans_ppl", 0.0), 0.0))
        score = 0.55 * delta_ans_ppl
        if count_math_anchors(s) >= 3:
            score += 0.20
        if "=" in s:
            score += 0.15
        score += 0.10 * (i / max(1, n - 1))
        key_raw.append(score)

    # 3) v3 heuristic
    heur_raw = v3_step_scores(steps)

    student_risk = _minmax(student_risk_raw)
    keyness = _minmax(key_raw)
    heur = _minmax(heur_raw)

    final_scores = []
    for i in range(len(steps)):
        sc = (
            float(target_w_student) * student_risk[i]
            + float(target_w_v3) * heur[i]
            + float(target_w_key) * keyness[i]
        )
        final_scores.append(sc)

    best_idx = max(range(len(final_scores)), key=lambda i: final_scores[i])

    return best_idx, {
        "fallback_to_v3": False,
        "reason": "student_aware",
        "best_idx": best_idx,
        "best_score": final_scores[best_idx],
        "student_risk_raw": student_risk_raw,
        "student_risk": student_risk,
        "key_raw": key_raw,
        "keyness": keyness,
        "heur_raw": heur_raw,
        "heur": heur,
        "final_scores": final_scores,
        "step_infos": infos,
    }


def build_student_feedback(target_debug: Dict, target_idx: int) -> str:
    infos = target_debug.get("step_infos", [])
    if not infos or target_idx >= len(infos):
        return ""

    info = infos[target_idx]
    return (
        "Student difficulty hints for this target step:\n"
        f"- step_ppl={_safe_float(info.get('step_ppl', 0.0), 0.0):.4f}\n"
        f"- step_entropy={_safe_float(info.get('step_entropy', 0.0), 0.0):.4f}\n"
        f"- step_margin={_safe_float(info.get('step_margin', 0.0), 0.0):.4f}\n"
        f"- delta_ans_ppl={_safe_float(info.get('delta_ans_ppl', 0.0), 0.0):.4f}\n"
        f"- jump_score={_safe_float(info.get('jump_score', 0.0), 0.0):.4f}\n"
        "Interpretation: this is likely a step where a smaller student model has difficulty predicting "
        "or following the local reasoning. Reduce hidden jumps and make the bridge more executable.\n"
    )


# -----------------------------
# prompt
# -----------------------------
def build_local_fix_prompt(question: str, steps: List[str], target_idx: int, student_feedback: str = "") -> str:
    step_block = "\n".join([f"Step {i+1}: {s}" for i, s in enumerate(steps)])
    target_step = steps[target_idx]

    prev_text = "\n".join([f"Step {i+1}: {steps[i]}" for i in range(max(0, target_idx - 2), target_idx)])
    next_text = "\n".join([f"Step {i+1}: {steps[i]}" for i in range(target_idx + 1, min(len(steps), target_idx + 3))])

    if not prev_text.strip():
        prev_text = "(empty)"
    if not next_text.strip():
        next_text = "(empty)"

    feedback_block = student_feedback.strip()
    if not feedback_block:
        feedback_block = "(none)"

    return f"""
You are repairing ONE local part of an existing math chain-of-thought.

Goal:
- reduce hidden jumps,
- add a missing bridge if needed,
- preserve the original structure,
- preserve equations / numbers / symbols,
- do NOT rewrite the whole solution.

You must only operate around the target step.

Problem:
{question}

Full existing solution:
{step_block}

Target step to improve:
Step {target_idx + 1}: {target_step}

Previous local context:
{prev_text}

Next local context:
{next_text}

Student-side difficulty feedback:
{feedback_block}

Return JSON only, with one of these forms:

1) replace the target step:
{{
  "action": "replace",
  "new_steps": ["..."]
}}

2) insert exactly one bridge step after the target step:
{{
  "action": "insert_after",
  "new_steps": ["..."]
}}

Rules:
- Keep the edit local.
- Do not rewrite unrelated parts.
- Do not output the whole solution.
- Usually keep new_steps short.
- Preserve mathematical anchors.
- Focus especially on making the target step easier for a smaller student model to follow.
""".strip()


def parse_local_fix_json(raw: str) -> Optional[Tuple[str, List[str]]]:
    txt = (raw or "").strip()
    if not txt:
        return None

    m = re.search(r"\{[\s\S]*\}", txt)
    if m:
        txt = m.group(0)

    try:
        obj = json.loads(txt)
    except Exception:
        return None

    action = str(obj.get("action", "")).strip()
    new_steps = obj.get("new_steps", [])

    if action not in {"replace", "insert_after"}:
        return None
    if not isinstance(new_steps, list):
        return None

    cleaned = []
    for s in new_steps:
        s = normalize_text(str(s))
        if s:
            cleaned.append(s)

    if not cleaned:
        return None

    return action, cleaned


def apply_local_edit(steps: List[str], target_idx: int, action: str, new_steps: List[str]) -> List[str]:
    steps = steps[:]
    if action == "replace":
        return steps[:target_idx] + new_steps + steps[target_idx + 1:]
    if action == "insert_after":
        return steps[:target_idx + 1] + new_steps + steps[target_idx + 1:]
    return steps


# -----------------------------
# quality gate
# -----------------------------
def quality_gate(base_steps: List[str], new_steps: List[str]) -> Tuple[bool, str]:
    if not new_steps:
        return False, "empty"

    base_text = join_steps(base_steps)
    new_text = join_steps(new_steps)

    if not new_text.strip():
        return False, "blank"

    base_words = len(re.findall(r"\S+", base_text))
    new_words = len(re.findall(r"\S+", new_text))

    if new_words > max(int(base_words * 1.12), base_words + 35):
        return False, "too_long"

    if len(new_steps) > len(base_steps) + 2:
        return False, "too_many_steps"

    base_anchor = count_math_anchors(base_text)
    new_anchor = count_math_anchors(new_text)
    if base_anchor >= 3 and new_anchor < max(1, int(base_anchor * 0.5)):
        return False, "lost_math_anchor"

    if has_boxed(base_text) and not has_boxed(new_text):
        return False, "lost_boxed"

    return True, "ok"


# -----------------------------
# teacher model fallback
# -----------------------------
def _is_quota_or_rate_limit_error(e: Exception) -> bool:
    msg = str(e).lower()
    return (
        "429" in msg
        or "ratelimit" in msg
        or "rate limit" in msg
        or "too many requests" in msg
        or "insufficient_quota" in msg
        or "quota" in msg
        or "exceeded your current quota" in msg
        or "负载已饱和" in msg
    )


def _call_llm_with_model(prompt: str, model: str, temperature: float, top_p: float, max_tokens: int) -> str:
    out = call_llm(
        prompt=prompt,
        model=model,
        temp=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        clean_md=False,
    )
    return normalize_text(out)


def call_fix_api(
    prompt: str,
    model: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    retries: int = 3,
    fallback_model: str = "gpt-4.1-mini",
) -> Tuple[str, str]:
    """
    return:
      (output_text, actual_model_used)
    """
    last_err = None

    # try primary model first
    for k in range(retries):
        try:
            out = _call_llm_with_model(prompt, model, temperature, top_p, max_tokens)
            if out:
                return out, model
        except Exception as e:
            last_err = e
            if _is_quota_or_rate_limit_error(e):
                break
        time.sleep(1.5 * (k + 1))

    # if quota / rate-limit on gpt-4o-mini, fallback to gpt-4.1-mini
    if fallback_model and fallback_model != model:
        for k in range(retries):
            try:
                out = _call_llm_with_model(prompt, fallback_model, temperature, top_p, max_tokens)
                if out:
                    return out, fallback_model
            except Exception as e:
                last_err = e
            time.sleep(1.5 * (k + 1))

    if last_err is not None:
        raise last_err
    return "", model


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
    target_w_student: float,
    target_w_v3: float,
    target_w_key: float,
    cons_samples: int,
) -> Dict:
    question = str(item.get("question", "")).strip()
    existing_cot = extract_existing_cot(item)

    if not question or not existing_cot:
        raise ValueError("missing question or existing cot")

    base_steps = split_steps(existing_cot)
    if not base_steps:
        raise ValueError("cannot split existing cot")

    proxy_answer = extract_proxy_final_answer(existing_cot)

    target_idx, target_debug = choose_target_step_v6(
        question,
        base_steps,
        proxy_answer,
        target_w_student=target_w_student,
        target_w_v3=target_w_v3,
        target_w_key=target_w_key,
        cons_samples=cons_samples,
    )

    student_feedback = build_student_feedback(target_debug, target_idx)
    prompt = build_local_fix_prompt(question, base_steps, target_idx, student_feedback)

    raw, actual_fix_model = call_fix_api(
        prompt=prompt,
        model=model,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        retries=3,
        fallback_model=fallback_model,
    )

    parsed = parse_local_fix_json(raw)

    fallback = False
    reason = "ok"
    action = "keep"

    if parsed is None:
        final_steps = base_steps
        fallback = True
        reason = "bad_json"
    else:
        action, local_steps = parsed
        edited_steps = apply_local_edit(base_steps, target_idx, action, local_steps)
        ok, reason = quality_gate(base_steps, edited_steps)
        if ok:
            final_steps = edited_steps
        else:
            final_steps = base_steps
            fallback = True

    fixed_cot = join_steps(final_steps)

    debug_info = {
        "version": "v6_studentlite",
        "requested_fix_model": model,
        "actual_fix_model": actual_fix_model,
        "target_step_idx": target_idx,
        "target_step_1based": target_idx + 1,
        "action": action,
        "fallback": fallback,
        "reason": reason,
        "proxy_answer": proxy_answer,
        "target_select_debug": target_debug,
        "base_n_steps": len(base_steps),
        "final_n_steps": len(final_steps),
        "base_words": len(re.findall(r"\S+", join_steps(base_steps))),
        "final_words": len(re.findall(r"\S+", fixed_cot)),
    }

    return build_train_record(item, fixed_cot, debug_info)


def main():
    global STUDENT

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_jsonl",
        type=str,
        default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_final.jsonl",
    )
    parser.add_argument(
        "--output_jsonl",
        type=str,
        default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_localfix_v6_studentlite.jsonl",
    )

    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--fallback_model", type=str, default="gpt-4.1-mini")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_tokens", type=int, default=420)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--flush_every", type=int, default=20)

    parser.add_argument("--student_model_path", type=str, default="/data1/xzh/models/Qwen2.5-Math-1.5B")
    parser.add_argument("--student_device", type=str, default="cuda")
    parser.add_argument("--student_dtype", type=str, default="float16")
    parser.add_argument("--student_max_source_len", type=int, default=1024)
    parser.add_argument("--student_max_target_len", type=int, default=128)
    parser.add_argument("--cons_samples", type=int, default=0)

    parser.add_argument("--target_w_student", type=float, default=1.0)
    parser.add_argument("--target_w_v3", type=float, default=0.55)
    parser.add_argument("--target_w_key", type=float, default=0.45)

    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output_jsonl), exist_ok=True)

    STUDENT = StudentScorer(StudentCfg(
        model_path=args.student_model_path,
        device=args.student_device,
        dtype=args.student_dtype,
        max_source_len=args.student_max_source_len,
        max_target_len=args.student_max_target_len,
    ))

    rows = load_jsonl(args.input_jsonl)
    done_ids = read_done_ids(args.output_jsonl)
    pending = [x for x in rows if str(x.get("sample_id", "")).strip() not in done_ids]

    print(f"Loaded rows: {len(rows)}")
    print(f"Already done: {len(done_ids)}")
    print(f"Pending: {len(pending)}")
    print(f"num_workers={args.num_workers}")
    print(f"teacher_model={args.model}")
    print(f"fallback_model={args.fallback_model}")
    print(f"student_model_path={args.student_model_path}")

    buffer = []

    def flush():
        nonlocal buffer
        if buffer:
            append_jsonl(args.output_jsonl, buffer)
            buffer = []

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
                args.target_w_student,
                args.target_w_v3,
                args.target_w_key,
                args.cons_samples,
            ): item
            for item in pending
        }

        pbar = tqdm(total=len(pending), desc="Local step fix v6 student-lite")
        for fut in as_completed(futures):
            item = futures[fut]
            sid = str(item.get("sample_id", "")).strip()
            try:
                out = fut.result()
                buffer.append(out)
                if len(buffer) >= args.flush_every:
                    flush()
            except Exception as e:
                print(f"[ERROR] sample_id={sid} failed: {e}")
            pbar.update(1)
        pbar.close()

    flush()
    print(f"Done. Saved to: {args.output_jsonl}")


if __name__ == "__main__":
    main()