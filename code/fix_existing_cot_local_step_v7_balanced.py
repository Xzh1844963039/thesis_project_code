#gap_repro/fix_existing_cot_local_step_v7_balanced.py
import argparse
import json
import os
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Any, Tuple

from llm_api import call_llm
from tqdm import tqdm

from src.student_scorer import StudentScorer, StudentCfg
from src.step_metrics import analyze_steps_with_student


SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."
STUDENT = None
STUDENT_LOCK = threading.Lock()

CAND_TYPES = ["step_split", "bridge_insert", "local_correct", "pivot_highlight"]
TYPE_BONUS = {
    "step_split": 0.32,
    "bridge_insert": 0.16,
    "local_correct": 0.28,
    "pivot_highlight": 0.30,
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
    return "\n".join([x.strip() for x in steps if str(x).strip()]).strip()


def has_boxed(text: str) -> bool:
    return bool(re.search(r"\\boxed\s*\{", text or ""))


def count_math_anchors(text: str) -> int:
    if not text:
        return 0
    score = 0
    score += len(re.findall(r"\\[A-Za-z]+", text))
    score += len(re.findall(r"-?\d+(?:\.\d+)?", text))
    score += text.count("=")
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
    ]
    return any(x in low for x in cues)


# -----------------------------
# target selection
# -----------------------------
def v3_like_step_score(step: str, idx: int, n_steps: int) -> float:
    words = len(re.findall(r"\S+", step))
    anchors = count_math_anchors(step)
    low = step.lower()

    score = 0.0
    score += min(words / 40.0, 2.5)
    if anchors >= 3:
        score += 1.0
    if "=" in step:
        score += 0.6
    if any(x in low for x in ["therefore", "thus", "hence", "so", "it follows"]):
        score += 0.8
    if any(x in low for x in ["obviously", "clearly", "directly", "immediately"]):
        score += 1.0
    score += 0.8 * (idx / max(1, n_steps - 1))

    # avoid answer tail
    if idx >= n_steps - 2:
        score -= 2.5
    if is_final_answer_step(step):
        score -= 3.0
    return score


def choose_targets(student: StudentScorer, q: str, steps: List[str], gold_answer: str, topk: int) -> List[Dict[str, Any]]:
    with STUDENT_LOCK:
        infos = analyze_steps_with_student(student, q, steps, gold_answer, cons_samples=0)

    n = len(steps)
    out = []
    for i, s in enumerate(steps):
        if i >= n - 2:
            continue
        if is_final_answer_step(s):
            continue

        info = infos[i] if i < len(infos) else {}
        heur = v3_like_step_score(s, i, n)
        delta = float(info.get("delta_ans_ppl", 0.0) or 0.0)
        ent = float(info.get("step_entropy", 0.0) or 0.0)
        jump = float(info.get("jump_score", 0.0) or 0.0)
        hybrid = 0.65 * heur + 0.85 * delta + 0.25 * ent + 0.20 * jump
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
# teacher prompt / parsing
# -----------------------------
def build_feedback(target: Dict[str, Any]) -> str:
    info = target.get("step_info", {}) or {}
    return (
        f'- step_entropy={float(info.get("step_entropy", 0.0) or 0.0):.4f}\n'
        f'- step_margin={float(info.get("step_margin", 0.0) or 0.0):.4f}\n'
        f'- delta_ans_ppl={float(info.get("delta_ans_ppl", 0.0) or 0.0):.4f}\n'
        f'- jump_score={float(info.get("jump_score", 0.0) or 0.0):.4f}\n'
        'Do NOT edit the final answer sentence. Focus on clarifying an interior reasoning step.'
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
  "local_correct": "...",
  "pivot_highlight": "..."
}}

Rules:
- Every field must be a REAL candidate, not empty.
- step_split must use " || " to separate 2 short steps.
- bridge_insert must be one short bridge step to insert AFTER the target step.
- local_correct must be one corrected / clarified replacement for the target step.
- pivot_highlight must be one short step that makes the key local pivot explicit.
- Do NOT edit the final answer sentence.
- Do NOT mention boxed answer.
- Keep equations, substitutions, and variables.
- Keep every candidate concise and local.
- No markdown fences.
""".strip()


def teacher_generate(prompt: str, model: str, fallback_model: str, temperature: float, top_p: float, max_tokens: int, retries: int = 3) -> str:
    last_err = None
    models = [model] + ([fallback_model] if fallback_model and fallback_model != model else [])
    for k in range(retries):
        for mm in models:
            try:
                out = call_llm(prompt=prompt, model=mm, temp=temperature, top_p=top_p, max_tokens=max_tokens, clean_md=False)
                out = normalize_text(out)
                if out:
                    return out
            except Exception as e:
                last_err = e
        time.sleep(0.8 * (k + 1))
    if last_err is not None:
        raise last_err
    return ""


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
        s = normalize_text(s)
        s = re.sub(r"^Step\s*\d+\s*:\s*", "", s, flags=re.I).strip()
        return clip_words(s, 22)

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
# apply / score / gate
# -----------------------------
def apply_candidate(base_steps: List[str], target_idx: int, cand: Dict[str, Any], max_total_steps: int) -> List[str]:
    typ = cand["type"]
    new_units = [normalize_text(x) for x in cand.get("new_steps", []) if normalize_text(x)]
    if not new_units:
        return base_steps[:]

    if typ in {"bridge_insert", "pivot_highlight"}:
        out = base_steps[:target_idx + 1] + new_units + base_steps[target_idx + 1:]
    else:
        out = base_steps[:target_idx] + new_units + base_steps[target_idx + 1:]

    # preserve original final answer tail
    if len(base_steps) >= 1 and len(out) >= 1:
        out[-1] = base_steps[-1]
    if len(base_steps) >= 2 and len(out) >= 2:
        out[-2] = base_steps[-2]

    if len(out) > max_total_steps:
        out = out[:max_total_steps]
    return out


def cheap_candidate_score(base_steps: List[str], target_idx: int, cand: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
    orig_step = base_steps[target_idx]
    new_steps = cand.get("new_steps", [])
    typ = cand.get("type", "")

    overlap = local_anchor_overlap(orig_step, " ".join(new_steps))
    anchor_bonus = min(1.2, overlap + (0.10 if re.search(r"-?\d|=|\\[A-Za-z]+", " ".join(new_steps)) else 0.0))
    type_bonus = TYPE_BONUS.get(typ, 0.0)
    new_vocab = len(set(re.findall(r"[A-Za-z]+", " ".join(new_steps).lower())) - set(re.findall(r"[A-Za-z]+", orig_step.lower())))
    novelty_bonus = 0.12 if new_vocab >= 2 else 0.0
    score = 0.55 * anchor_bonus + 0.55 * type_bonus + novelty_bonus
    return score, {
        "anchor_bonus": anchor_bonus,
        "type_bonus": type_bonus,
        "novelty_bonus": novelty_bonus,
    }


def quality_gate(base_steps: List[str], edited_steps: List[str], target_idx: int, cand: Dict[str, Any], max_total_steps: int) -> Tuple[bool, str]:
    base_text = join_steps(base_steps)
    new_text = join_steps(edited_steps)
    if not new_text.strip():
        return False, "blank"

    base_words = len(re.findall(r"\S+", base_text))
    new_words = len(re.findall(r"\S+", new_text))
    local_text = join_steps(cand.get("new_steps", []))
    local_words = len(re.findall(r"\S+", local_text))

    if len(edited_steps) > max_total_steps:
        return False, "too_many_steps"
    if new_words > max(int(base_words * 1.18), base_words + 34):
        return False, "too_long"
    if local_words > 24:
        return False, "local_too_long"

    overlap = local_anchor_overlap(base_steps[target_idx], local_text)
    if overlap < 0.06:
        return False, "anchor_too_low"
    return True, "ok"


def accept_candidate(cand_type: str, score: float, cand_steps: List[str]) -> bool:
    text = " ".join(cand_steps)
    has_anchor = bool(re.search(r"-?\d|=|\\[A-Za-z]+", text))

    if cand_type == "bridge_insert":
        return score >= 0.58 and has_anchor
    if cand_type == "pivot_highlight":
        return score >= 0.56 and has_anchor
    if cand_type == "local_correct":
        return score >= 0.50 and has_anchor
    if cand_type == "step_split":
        return score >= 0.52 and len(cand_steps) == 2
    return score >= 0.55


# -----------------------------
# main process
# -----------------------------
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
) -> Dict:
    q = str(item.get("question", "")).strip()
    existing_cot = extract_existing_cot(item)
    gold_answer = str(item.get("gold_answer", "") or item.get("final_answer", "") or item.get("answer", "")).strip()

    if not q or not existing_cot:
        raise ValueError("missing question or existing cot")

    base_steps = split_steps(existing_cot)
    if len(base_steps) < 3:
        raise ValueError("too_few_steps")

    student = get_student(student_model_path, student_device, student_dtype, student_max_source_len, student_max_target_len)
    targets = choose_targets(student, q, base_steps, gold_answer, topk=target_topk)

    all_eval_infos = []
    valid = []

    for target in targets:
        target_idx = int(target["idx"])
        prompt = build_prompt(q, base_steps, target_idx, build_feedback(target))
        raw = teacher_generate(prompt, model, fallback_model, temperature, top_p, max_tokens)
        cands = parse_candidates_json(raw)

        all_eval_infos.append({
            "target_idx": target_idx,
            "target_1based": target_idx + 1,
            "target_score": float(target["score"]),
            "raw_preview": raw[:220],
        })

        for cand in cands:
            edited_steps = apply_candidate(base_steps, target_idx, cand, max_total_steps=max_total_steps)
            changed = join_steps(edited_steps) != join_steps(base_steps)
            ok, reason = quality_gate(base_steps, edited_steps, target_idx, cand, max_total_steps=max_total_steps)
            if not ok:
                all_eval_infos.append({
                    "target_idx": target_idx,
                    "target_1based": target_idx + 1,
                    "cand_type": cand["type"],
                    "cand_steps": cand["new_steps"],
                    "gate_reason": reason,
                })
                continue

            score, meta = cheap_candidate_score(base_steps, target_idx, cand)
            accepted = changed and accept_candidate(cand["type"], score, cand["new_steps"])
            all_eval_infos.append({
                "target_idx": target_idx,
                "target_1based": target_idx + 1,
                "cand_type": cand["type"],
                "cand_steps": cand["new_steps"],
                "cheap_score": score,
                "changed": changed,
                "accepted": accepted,
                **meta,
            })
            if accepted:
                valid.append((score, cand, edited_steps, meta, target_idx))

    if valid:
        valid.sort(key=lambda x: x[0], reverse=True)
        best_score, best_cand, best_steps, best_meta, chosen_target_idx = valid[0]
        changed = True
        chosen_type = best_cand["type"]
        fixed_cot = join_steps(best_steps)
        reason = "best_valid_non_keep"
        chosen_steps = best_cand.get("new_steps", [])
        final_n_steps = len(best_steps)
    else:
        changed = False
        chosen_type = "keep"
        fixed_cot = join_steps(base_steps)
        reason = "no_valid_non_keep_candidate"
        chosen_steps = []
        final_n_steps = len(base_steps)
        best_meta = {}
        chosen_target_idx = int(targets[0]["idx"])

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
        "fix_debug": {
            "version": "v7_balanced",
            "chosen_target_idx": chosen_target_idx,
            "chosen_target_1based": chosen_target_idx + 1,
            "chosen_candidate_type": chosen_type,
            "chosen_candidate_steps": chosen_steps,
            "chosen_meta": best_meta,
            "changed": bool(changed),
            "fallback": not bool(changed),
            "reason": reason,
            "base_n_steps": len(base_steps),
            "final_n_steps": final_n_steps,
            "candidate_eval_infos": all_eval_infos,
        },
    }


# -----------------------------
# cli
# -----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_jsonl", type=str, default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_final.jsonl")
    parser.add_argument("--output_jsonl", type=str, default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_localfix_v7_balanced_qwen25_math_1p5b_smoke100.jsonl")
    parser.add_argument("--max_samples", type=int, default=100)
    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--fallback_model", type=str, default="gpt-4.1-mini")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_tokens", type=int, default=400)
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--flush_every", type=int, default=10)

    parser.add_argument("--student_model_path", type=str, required=True)
    parser.add_argument("--student_device", type=str, default="cuda")
    parser.add_argument("--student_dtype", type=str, default="float16")
    parser.add_argument("--student_max_source_len", type=int, default=1024)
    parser.add_argument("--student_max_target_len", type=int, default=128)

    parser.add_argument("--target_topk", type=int, default=2)
    parser.add_argument("--max_total_steps", type=int, default=16)
    args = parser.parse_args()

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.makedirs(os.path.dirname(args.output_jsonl), exist_ok=True)

    rows = load_jsonl(args.input_jsonl, max_samples=args.max_samples)
    done_ids = read_done_ids(args.output_jsonl)
    pending = [x for x in rows if str(x.get("sample_id", "")).strip() not in done_ids]

    print(f"Loaded rows: {len(rows)}")
    print(f"Already done: {len(done_ids)}")
    print(f"Pending: {len(pending)}")
    print(f"num_workers={args.num_workers}")
    print(f"teacher_model={args.model}")
    print(f"fallback_model={args.fallback_model}")
    print(f"student_model_path={args.student_model_path}")

    buffer: List[Dict] = []
    changed_counter = 0
    cand_counter = Counter()

    def flush():
        nonlocal buffer
        if buffer:
            append_jsonl(args.output_jsonl, buffer)
            buffer = []

    with ThreadPoolExecutor(max_workers=1) as ex:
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
            )
            futures[fut] = item

        pbar = tqdm(total=len(pending), desc="Local step fix v7 balanced")
        for fut in as_completed(futures):
            item = futures[fut]
            sid = str(item.get("sample_id", "")).strip()
            try:
                out = fut.result()
                dbg = out.get("fix_debug", {})
                if dbg.get("changed", False):
                    changed_counter += 1
                cand_counter[str(dbg.get("chosen_candidate_type", "keep"))] += 1
                buffer.append(out)
                if len(buffer) >= args.flush_every:
                    flush()
            except Exception as e:
                print(f"[ERROR] sample_id={sid} failed: {e}")
            pbar.update(1)
        pbar.close()

    flush()
    total_done = len(pending)
    changed_ratio = (changed_counter / total_done) if total_done > 0 else 0.0
    print(f"changed={changed_counter}/{total_done} ({changed_ratio:.4f})")
    print("candidate_types=", dict(cand_counter))
    print(f"Done. Saved to: {args.output_jsonl}")


if __name__ == "__main__":
    main()
