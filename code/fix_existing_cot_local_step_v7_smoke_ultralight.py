#gap_repro/fix_existing_cot_local_step_v7_smoke_ultralight.py

import argparse

import json
import os
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Tuple, Any

from llm_api import call_llm
from tqdm import tqdm

from src.student_scorer import StudentScorer, StudentCfg
from src.step_metrics import analyze_steps_with_student


SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."

STUDENT = None
STUDENT_LOCK = threading.Lock()

RICH_TYPES = [
    "step_split",
    "pedagogical_rewrite",
    "bridge_insert",
    "local_correct",
    "strategy_explicit",
    "pivot_highlight",
]

TYPE_BONUS = {
    "step_split": 0.30,
    "pedagogical_rewrite": 0.16,
    "bridge_insert": 0.18,
    "local_correct": 0.28,
    "strategy_explicit": 0.34,
    "pivot_highlight": 0.36,
}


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


def extract_last_boxed(text: str) -> str:
    if not text:
        return ""
    ms = re.findall(r"\\boxed\s*\{([\s\S]*?)\}", text)
    return ms[-1].strip() if ms else ""


def restore_boxed_if_needed(base_text: str, new_text: str) -> str:
    if has_boxed(base_text) and (not has_boxed(new_text)):
        boxed = extract_last_boxed(base_text)
        if boxed:
            new_text = new_text.rstrip() + f"\nTherefore, the final answer is \\boxed{{{boxed}}}."
    return normalize_text(new_text)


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
    if "+" in text:
        toks.append("+")
    if "-" in text:
        toks.append("-")
    if "*" in text:
        toks.append("*")
    if "/" in text:
        toks.append("/")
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


def compute_target_scores(student: StudentScorer, q: str, steps: List[str], gold_answer: str) -> List[Dict[str, Any]]:
    with STUDENT_LOCK:
        infos = analyze_steps_with_student(student, q, steps, gold_answer, cons_samples=0)

    out = []
    n = len(steps)
    for i, s in enumerate(steps):
        info = infos[i] if i < len(infos) else {}
        delta = float(info.get("delta_ans_ppl", 0.0) or 0.0)
        ent = float(info.get("step_entropy", 0.0) or 0.0)
        jump = float(info.get("jump_score", 0.0) or 0.0)

        keyness = 0.0
        if count_math_anchors(s) >= 3:
            keyness += 0.25
        if "=" in s:
            keyness += 0.20
        if re.search(r"\b(key|rewrite|reduce|substitut|factor|observation|let|therefore|thus|hence|clearly|directly|immediately)\b", s, flags=re.I):
            keyness += 0.35
        keyness += 0.20 * (i / max(1, n - 1))

        score = delta + 0.35 * ent + 0.25 * jump + 0.40 * keyness
        out.append({
            "idx": i,
            "score": score,
            "keyness": keyness,
            "step_info": info,
        })
    out.sort(key=lambda x: x["score"], reverse=True)
    return out


def build_feedback(target: Dict[str, Any]) -> str:
    info = target.get("step_info", {}) or {}
    return (
        f'- step_entropy={float(info.get("step_entropy", 0.0) or 0.0):.4f}\n'
        f'- step_margin={float(info.get("step_margin", 0.0) or 0.0):.4f}\n'
        f'- delta_ans_ppl={float(info.get("delta_ans_ppl", 0.0) or 0.0):.4f}\n'
        f'- jump_score={float(info.get("jump_score", 0.0) or 0.0):.4f}\n'
        f'- keyness={float(target.get("keyness", 0.0) or 0.0):.4f}\n'
        'Please reduce hidden jumps and preserve mathematical anchors. Prefer a local but genuinely helpful edit.'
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
You are repairing ONE local part of an existing math chain-of-thought.

Goal:
- reduce hidden jumps,
- preserve equations / numbers / variables,
- keep the edit local,
- make the reasoning easier for a smaller student model to learn.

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

Return JSON only:
{{
  "candidates": [
    {{"type": "step_split", "text": "step A || step B"}},
    {{"type": "pedagogical_rewrite", "text": "..."}},
    {{"type": "bridge_insert", "text": "..."}},
    {{"type": "local_correct", "text": "..."}},
    {{"type": "strategy_explicit", "text": "..."}},
    {{"type": "pivot_highlight", "text": "..."}}
  ]
}}

Rules:
- Keep each candidate local.
- Do NOT rewrite the whole solution.
- step_split should usually produce 2 short steps using " || ".
- Most other types should be 1 short step.
- Preserve mathematical anchors.
- Keep outputs concise.
- No markdown fences.
""".strip()


def teacher_generate(prompt: str, model: str, fallback_model: str, temperature: float, top_p: float, max_tokens: int, retries: int = 4) -> str:
    last_err = None
    models = [model] + ([fallback_model] if fallback_model and fallback_model != model else [])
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


def parse_candidates_json(raw: str, max_expand_steps: int) -> List[Dict[str, Any]]:
    txt = (raw or "").strip()
    if not txt:
        return []
    m = re.search(r"\{[\s\S]*\}", txt)
    if m:
        txt = m.group(0)

    def clean_step(s: str) -> str:
        s = normalize_text(s)
        s = re.sub(r"^Step\s*\d+\s*:\s*", "", s, flags=re.I).strip()
        return s

    out = []
    try:
        obj = json.loads(txt)
        cands = obj.get("candidates", [])
        if isinstance(cands, list):
            for it in cands:
                if not isinstance(it, dict):
                    continue
                typ = str(it.get("type", "") or "").strip()
                if typ not in RICH_TYPES:
                    continue
                text = normalize_text(str(it.get("text", "") or ""))
                if not text:
                    continue
                if typ == "step_split":
                    parts = [clean_step(x) for x in text.split("||")]
                    parts = [x for x in parts if x][: max(2, max_expand_steps)]
                    if len(parts) >= 2:
                        out.append({"type": typ, "new_steps": parts})
                else:
                    one = clean_step(text)
                    if one:
                        out.append({"type": typ, "new_steps": [clip_words(one, 32)]})
    except Exception:
        pass

    seen = set()
    uniq = []
    for c in out:
        key = (c["type"], tuple(c["new_steps"]))
        if key in seen:
            continue
        seen.add(key)
        uniq.append(c)
    return uniq


def apply_candidate(base_steps: List[str], target_idx: int, cand: Dict[str, Any], max_total_steps: int) -> List[str]:
    typ = cand["type"]
    new_units = [normalize_text(x) for x in cand.get("new_steps", []) if normalize_text(x)]
    if not new_units:
        return base_steps[:]

    if typ in {"bridge_insert", "strategy_explicit", "pivot_highlight"}:
        out = base_steps[:target_idx + 1] + new_units + base_steps[target_idx + 1:]
    else:
        out = base_steps[:target_idx] + new_units + base_steps[target_idx + 1:]

    if len(out) > max_total_steps:
        out = out[:max_total_steps]

    out_text = restore_boxed_if_needed(join_steps(base_steps), join_steps(out))
    out_steps = split_steps(out_text)
    return out_steps[:max_total_steps]


def surface_only_penalty(orig_step: str, new_steps: List[str]) -> float:
    orig_toks = set(re.findall(r"[A-Za-z0-9\\_=+\-/*]+", (orig_step or "").lower()))
    new_toks = set(re.findall(r"[A-Za-z0-9\\_=+\-/*]+", " ".join(new_steps).lower()))
    if not orig_toks or not new_toks:
        return 0.12
    overlap = len(orig_toks & new_toks) / max(1, len(orig_toks | new_toks))
    return 0.18 if overlap > 0.86 else 0.0


def cheap_candidate_score(base_steps: List[str], target_idx: int, cand: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
    orig_step = base_steps[target_idx]
    new_steps = cand.get("new_steps", [])
    typ = cand.get("type", "")
    overlap = local_anchor_overlap(orig_step, " ".join(new_steps))
    anchor_bonus = min(1.2, overlap + (0.12 if re.search(r"-?\d|=|\\[A-Za-z]+", " ".join(new_steps)) else 0.0))
    type_bonus = TYPE_BONUS.get(typ, 0.0)
    surface_pen = surface_only_penalty(orig_step, new_steps)
    short_bonus = 0.10 if len(re.findall(r"\S+", " ".join(new_steps))) <= 28 else 0.0
    score = 0.42 * anchor_bonus + 0.48 * type_bonus + short_bonus - surface_pen
    return score, {
        "anchor_bonus": anchor_bonus,
        "type_bonus": type_bonus,
        "surface_penalty": surface_pen,
        "short_bonus": short_bonus,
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
    typ = cand.get("type", "")

    if len(edited_steps) > max_total_steps:
        return False, "too_many_steps"
    if new_words > max(int(base_words * 1.18), base_words + 36):
        return False, "too_long"
    if has_boxed(base_text) and not has_boxed(new_text):
        return False, "lost_boxed"

    overlap = local_anchor_overlap(base_steps[target_idx], local_text)
    if typ in {"bridge_insert", "strategy_explicit", "pivot_highlight"}:
        if local_words > 26:
            return False, "insert_too_long"
        if overlap < 0.08 and typ == "bridge_insert":
            return False, "anchor_too_low"
    else:
        if local_words > 42:
            return False, "replace_too_long"
        if overlap < 0.18:
            return False, "anchor_too_low"

    return True, "ok"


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
    max_candidates_from_teacher: int,
    max_expand_steps: int,
    max_total_steps: int,
) -> Dict:
    q = str(item.get("question", "")).strip()
    existing_cot = extract_existing_cot(item)
    gold_answer = str(item.get("gold_answer", "") or item.get("final_answer", "") or item.get("answer", "")).strip()

    if not q or not existing_cot:
        raise ValueError("missing question or existing cot")

    base_steps = split_steps(existing_cot)
    if not base_steps:
        raise ValueError("cannot split cot")

    student = get_student(student_model_path, student_device, student_dtype, student_max_source_len, student_max_target_len)
    target_scores = compute_target_scores(student, q, base_steps, gold_answer)
    target = target_scores[0]
    target_idx = int(target["idx"])

    prompt = build_prompt(q, base_steps, target_idx, build_feedback(target))
    raw = teacher_generate(prompt, model, fallback_model, temperature, top_p, max_tokens)
    cands = parse_candidates_json(raw, max_expand_steps=max_expand_steps)[:max_candidates_from_teacher]

    best_score = -1e9
    best_cand = {"type": "keep", "new_steps": [base_steps[target_idx]]}
    best_steps = base_steps
    eval_infos = []

    for cand in cands:
        edited_steps = apply_candidate(base_steps, target_idx, cand, max_total_steps=max_total_steps)
        ok, reason = quality_gate(base_steps, edited_steps, target_idx, cand, max_total_steps=max_total_steps)
        if not ok:
            eval_infos.append({
                "cand_type": cand["type"],
                "cand_steps": cand["new_steps"],
                "gate_reason": reason,
            })
            continue

        score, meta = cheap_candidate_score(base_steps, target_idx, cand)
        changed = join_steps(edited_steps) != join_steps(base_steps)
        if not changed:
            score -= 0.40

        eval_infos.append({
            "cand_type": cand["type"],
            "cand_steps": cand["new_steps"],
            "cheap_score": score,
            "changed": changed,
            **meta,
        })

        if changed and score > best_score:
            best_score = score
            best_cand = cand
            best_steps = edited_steps

    changed = join_steps(best_steps) != join_steps(base_steps)
    chosen_type = best_cand["type"] if changed else "keep"
    fixed_cot = join_steps(best_steps if changed else base_steps)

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
            "version": "v7_smoke_ultralight_target_only",
            "target_idx": target_idx,
            "target_1based": target_idx + 1,
            "target_score": float(target["score"]),
            "target_keyness": float(target["keyness"]),
            "chosen_candidate_type": chosen_type,
            "chosen_candidate_steps": best_cand.get("new_steps", []),
            "changed": bool(changed),
            "fallback": not bool(changed),
            "reason": "accepted_candidate" if changed else "keep_or_no_valid_candidate",
            "base_n_steps": len(base_steps),
            "final_n_steps": len(best_steps if changed else base_steps),
            "candidate_eval_infos": eval_infos,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_jsonl", type=str, default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_final.jsonl")
    parser.add_argument("--output_jsonl", type=str, default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_localfix_v7_rich_student_qwen25_math_1p5b_smoke100.jsonl")
    parser.add_argument("--max_samples", type=int, default=-1)
    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--fallback_model", type=str, default="gpt-4.1-mini")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_tokens", type=int, default=600)
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--flush_every", type=int, default=10)

    parser.add_argument("--student_model_path", type=str, required=True)
    parser.add_argument("--student_device", type=str, default="cuda")
    parser.add_argument("--student_dtype", type=str, default="float16")
    parser.add_argument("--student_max_source_len", type=int, default=1024)
    parser.add_argument("--student_max_target_len", type=int, default=128)

    parser.add_argument("--max_candidates_from_teacher", type=int, default=4)
    parser.add_argument("--max_expand_steps", type=int, default=2)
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

    real_workers = 1
    buffer: List[Dict] = []
    changed_counter = 0
    cand_counter = Counter()

    def flush():
        nonlocal buffer
        if buffer:
            append_jsonl(args.output_jsonl, buffer)
            buffer = []

    with ThreadPoolExecutor(max_workers=real_workers) as ex:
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
                args.max_candidates_from_teacher,
                args.max_expand_steps,
                args.max_total_steps,
            )
            futures[fut] = item

        pbar = tqdm(total=len(pending), desc="Local step fix v7 smoke ultralight")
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
