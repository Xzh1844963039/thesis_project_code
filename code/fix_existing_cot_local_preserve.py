#gap_repro/fix_existing_cot_local_preserve.py
import argparse
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

from tqdm import tqdm

from llm_api import call_llm


SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."
DEFAULT_MODEL = "gpt-4o-mini"


# =========================================================
# IO
# =========================================================
def load_jsonl(path: str) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: str, rows: List[Dict]) -> None:
    if not rows:
        return
    with open(path, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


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
                sid = obj.get("sample_id", None)
                if sid is not None:
                    done.add(sid)
            except Exception:
                continue
    return done


# =========================================================
# text helpers
# =========================================================
def normalize_text(s: str) -> str:
    s = (s or "").replace("\r", "\n")
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def try_extract_assistant_answer_from_text(text: str) -> str:
    text = text or ""
    marker = "<|im_start|>assistant"
    if marker not in text:
        return ""
    idx = text.find(marker)
    tail = text[idx + len(marker):].strip()
    if tail.startswith("Answer:"):
        tail = tail[len("Answer:"):].strip()
    return tail


def extract_existing_cot(item: Dict) -> str:
    ans = str(item.get("answer", "") or "").strip()
    if ans:
        return normalize_text(ans)

    txt = str(item.get("text", "") or "")
    got = try_extract_assistant_answer_from_text(txt)
    return normalize_text(got)


def split_steps_heuristic(text: str) -> List[str]:
    text = normalize_text(text)
    if not text:
        return []

    # 先按换行粗切
    lines = [x.strip() for x in text.split("\n") if x.strip()]
    if len(lines) >= 3:
        return lines

    # 再按 Step/数字项切
    parts = re.split(r"(?=(?:^|\s)(?:Step\s*\d+[:.]|\d+[.)]))", text)
    parts = [x.strip() for x in parts if x.strip()]
    if len(parts) >= 3:
        return parts

    # 最后按句号粗切
    sents = re.split(r"(?<=[\.\!\?。])\s+", text)
    sents = [x.strip() for x in sents if x.strip()]
    return sents if sents else [text]


def has_boxed_answer(text: str) -> bool:
    return bool(re.search(r"\\boxed\s*\{", text or ""))


def extract_last_boxed(text: str) -> str:
    if not text:
        return ""
    matches = re.findall(r"\\boxed\s*\{([\s\S]*?)\}", text)
    if matches:
        return matches[-1].strip()
    return ""


def count_math_anchors(text: str) -> int:
    if not text:
        return 0
    score = 0
    score += len(re.findall(r"\\[A-Za-z]+", text))
    score += len(re.findall(r"-?\d+(?:\.\d+)?", text))
    score += text.count("=")
    return score


# =========================================================
# prompt
# =========================================================
def build_fix_prompt(question: str, cot: str, gold_hint: str = "") -> str:
    steps = split_steps_heuristic(cot)
    step_block = "\n".join([f"Step {i+1}: {s}" for i, s in enumerate(steps)])

    hint_block = ""
    if gold_hint:
        hint_block = f"""
Reference final answer (do not mention this in output, only use it to avoid drifting):
{gold_hint}
""".strip()

    return f"""
You are editing an EXISTING math chain-of-thought to make it easier for a smaller model to learn from.

Your job is NOT to rewrite everything from scratch.
Your job is to do LOCAL and MINIMAL fixes only where needed.

Main goal:
- reduce hidden jumps,
- make missing intermediate links explicit,
- preserve the original valid structure as much as possible,
- preserve equations / substitutions / numeric anchors,
- remove obvious redundancy only if safe,
- keep the reasoning mathematically consistent,
- keep the final answer explicit.

Important rules:
1. Prefer LOCAL edits over global rewrites.
2. If a step is already good, keep its meaning and structure.
3. Do NOT make the solution much longer unless truly necessary.
4. Keep useful equations and symbolic anchors.
5. Do NOT add meta commentary like "Here is the improved version".
6. Output only the final fixed solution.
7. Keep step-by-step style.
8. The final answer should remain clear, and if appropriate, keep it in boxed form.
9. If the original chain-of-thought already looks strong, only make very light edits.

Problem:
{question}

Original chain-of-thought:
{step_block}

{hint_block}
""".strip()


# =========================================================
# API wrapper
# =========================================================
def call_fix_api(
    prompt: str,
    model: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    retries: int = 3,
    sleep_seconds: float = 2.0,
) -> str:
    last_err = None
    for k in range(retries):
        try:
            out = call_llm(
                prompt=prompt,
                model=model,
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
        if k < retries - 1:
            time.sleep(sleep_seconds * (k + 1))
    if last_err is not None:
        raise last_err
    return ""


# =========================================================
# quality gate
# =========================================================
def quality_gate(original_cot: str, fixed_cot: str, gold_hint: str = "") -> Tuple[bool, str]:
    original_cot = normalize_text(original_cot)
    fixed_cot = normalize_text(fixed_cot)

    if not fixed_cot:
        return False, "empty"

    orig_steps = split_steps_heuristic(original_cot)
    new_steps = split_steps_heuristic(fixed_cot)

    if len(new_steps) == 0:
        return False, "no_steps"

    # 不要过度膨胀
    if len(new_steps) > max(len(orig_steps) + 4, int(len(orig_steps) * 1.8) + 1):
        return False, "too_long_by_steps"

    # 不要数学锚点丢太多
    orig_anchor = count_math_anchors(original_cot)
    new_anchor = count_math_anchors(fixed_cot)
    if orig_anchor >= 3 and new_anchor < max(1, int(orig_anchor * 0.45)):
        return False, "lost_too_many_math_anchors"

    # 如果原来有 boxed，修完最好别丢
    if has_boxed_answer(original_cot) and not has_boxed_answer(fixed_cot):
        return False, "lost_boxed_answer"

    # 如果给了 gold hint，且修后有 boxed，尽量保持最终答案一致
    if gold_hint and has_boxed_answer(fixed_cot):
        boxed = extract_last_boxed(fixed_cot)
        if boxed and normalize_text(boxed) != normalize_text(gold_hint):
            # 不直接判死刑，先弱放行；因为格式可能不同
            pass

    return True, "ok"


# =========================================================
# record builder
# =========================================================
def build_output_record(item: Dict, fixed_cot: str) -> Dict:
    question = str(item.get("question", "")).strip()

    text = (
        "<|im_start|>system\n"
        f"{SYSTEM_PROMPT}<|im_end|>\n"
        "<|im_start|>user\n"
        f"Question: {question}<|im_end|>\n"
        "<|im_start|>assistant\n"
        f"Answer: {fixed_cot}"
    )

    out = {
        "sample_id": item.get("sample_id"),
        "orig_idx": item.get("orig_idx", -1),
        "text": text,
        "question": question,
        "answer": fixed_cot,
        "data_source": item.get("data_source", ""),
        "ability": item.get("ability", ""),
        "extra_info": item.get("extra_info", {}),
        "base_answer": extract_existing_cot(item),
        "fix_source": "local_preserve_fix_from_existing_cot",
        "fix_model": DEFAULT_MODEL,
    }
    return out


# =========================================================
# worker
# =========================================================
def process_one(
    item: Dict,
    model: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
) -> Optional[Dict]:
    question = str(item.get("question", "")).strip()
    original_cot = extract_existing_cot(item)
    gold_hint = str(item.get("gold_answer", "") or "").strip()

    if not question:
        raise ValueError("missing question")
    if not original_cot:
        raise ValueError("missing original cot")

    prompt = build_fix_prompt(question, original_cot, gold_hint=gold_hint)
    fixed_cot = call_fix_api(
        prompt=prompt,
        model=model,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        retries=3,
        sleep_seconds=2.0,
    )

    ok, reason = quality_gate(original_cot, fixed_cot, gold_hint=gold_hint)

    # 如果修坏了，直接保底回退原 cot
    if not ok:
        fixed_cot = original_cot
        fallback = True
    else:
        fallback = False

    out = build_output_record(item, fixed_cot)
    out["fix_fallback"] = fallback
    out["fix_quality_reason"] = reason
    return out


# =========================================================
# main
# =========================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_jsonl",
        type=str,
        default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_final.jsonl",
    )
    parser.add_argument(
        "--output_jsonl",
        type=str,
        default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_fixed_v2.jsonl",
    )
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_tokens", type=int, default=1400)
    parser.add_argument("--num_workers", type=int, default=16)
    parser.add_argument("--flush_every", type=int, default=20)
    parser.add_argument("--sleep_between_submits", type=float, default=0.0)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output_jsonl), exist_ok=True)

    rows = load_jsonl(args.input_jsonl)
    done_ids = read_done_ids(args.output_jsonl)
    pending = [x for x in rows if x.get("sample_id") not in done_ids]

    print(f"Loaded rows: {len(rows)}")
    print(f"Already done: {len(done_ids)}")
    print(f"Pending: {len(pending)}")
    print(f"num_workers={args.num_workers}")

    lock = threading.Lock()
    buffer: List[Dict] = []

    def flush():
        nonlocal buffer
        if not buffer:
            return
        append_jsonl(args.output_jsonl, buffer)
        buffer = []

    with ThreadPoolExecutor(max_workers=args.num_workers) as ex:
        futures = {}
        for item in pending:
            fut = ex.submit(
                process_one,
                item,
                args.model,
                args.temperature,
                args.top_p,
                args.max_tokens,
            )
            futures[fut] = item
            if args.sleep_between_submits > 0:
                time.sleep(args.sleep_between_submits)

        pbar = tqdm(total=len(pending), desc="Fixing existing CoT")

        for fut in as_completed(futures):
            item = futures[fut]
            sid = item.get("sample_id", None)
            try:
                result = fut.result()
                if result is not None:
                    with lock:
                        buffer.append(result)
                        if len(buffer) >= args.flush_every:
                            flush()
                else:
                    print(f"[WARN] empty result sample_id={sid}")
            except Exception as e:
                print(f"[ERROR] sample_id={sid} failed: {e}")
            pbar.update(1)

        pbar.close()

    with lock:
        flush()

    print(f"Done. Saved to: {args.output_jsonl}")


if __name__ == "__main__":
    main()