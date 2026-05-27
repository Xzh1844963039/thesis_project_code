import argparse
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Tuple, Optional

from llm_api import call_llm
from tqdm import tqdm


SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."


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


def choose_target_step_v31(steps: List[str]) -> int:
    """
    在 v3 基础上做更稳的 target step 选择：
    - 仍然找“最像跳步/过密推导”的 step
    - 但降低最后一步、纯结论步、过短步的优先级
    - 更偏向需要 bridge 的中后段公式密集步
    """
    if not steps:
        return 0

    scores = []
    n = len(steps)

    for i, s in enumerate(steps):
        words = len(re.findall(r"\S+", s))
        anchors = count_math_anchors(s)
        low = s.lower()

        score = 0.0

        # v3 原本的主体逻辑
        score += min(words / 40.0, 2.5)

        if anchors >= 3:
            score += 1.0
        if "=" in s:
            score += 0.6

        if any(x in low for x in ["therefore", "thus", "hence", "so", "it follows"]):
            score += 0.8
        if any(x in low for x in ["obviously", "clearly", "directly", "immediately"]):
            score += 1.0

        pos_bonus = i / max(1, n - 1)
        score += 0.8 * pos_bonus

        # ===== v31 新增：更稳的抑制项 =====
        # 1) 过短步一般不是最值得修的
        if words <= 6:
            score -= 1.0
        elif words <= 10:
            score -= 0.4

        # 2) 最后一步通常是答案收束，不优先动
        if i == n - 1:
            score -= 1.25

        # 3) 倒数第二步轻微降权，避免总去碰结尾
        if i == n - 2:
            score -= 0.35

        # 4) 如果这一步本身像纯结论句，也降权
        if any(x in low for x in ["the answer is", "therefore the answer", "thus the answer", "hence the answer"]):
            score -= 1.2

        # 5) boxed 所在步尽量不动
        if "\\boxed" in s:
            score -= 1.5

        # 6) 更偏好“公式多 + 词也不少”的密集步
        if anchors >= 5 and words >= 12:
            score += 0.45

        scores.append(score)

    best_idx = max(range(len(steps)), key=lambda i: scores[i])
    return best_idx


def build_local_fix_prompt(question: str, steps: List[str], target_idx: int) -> str:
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


def quality_gate_v31(base_steps: List[str], edited_steps: List[str], target_idx: int, action: str, local_steps: List[str]) -> Tuple[bool, str]:
    """
    保留 v3 的整体 gate，再补一个很轻的局部 gate：
    - 不让局部改动丢太多 anchor
    - 不让 replace 改得离原步太远
    """
    if not edited_steps:
        return False, "empty"

    base_text = join_steps(base_steps)
    new_text = join_steps(edited_steps)

    if not new_text.strip():
        return False, "blank"

    base_words = len(re.findall(r"\S+", base_text))
    new_words = len(re.findall(r"\S+", new_text))

    # ===== v3 原 gate 原样保留 =====
    if new_words > max(int(base_words * 1.12), base_words + 35):
        return False, "too_long"

    if len(edited_steps) > len(base_steps) + 2:
        return False, "too_many_steps"

    base_anchor = count_math_anchors(base_text)
    new_anchor = count_math_anchors(new_text)
    if base_anchor >= 3 and new_anchor < max(1, int(base_anchor * 0.5)):
        return False, "lost_math_anchor"

    if has_boxed(base_text) and not has_boxed(new_text):
        return False, "lost_boxed"

    # ===== v31 只加一个“局部别飞”的约束 =====
    base_target = base_steps[target_idx]
    local_text = join_steps(local_steps)

    overlap = local_anchor_overlap(base_target, local_text)
    if overlap < 0.35:
        return False, "local_anchor_too_low"

    if action == "replace":
        base_target_words = len(re.findall(r"\S+", base_target))
        local_words = len(re.findall(r"\S+", local_text))
        if local_words > max(int(base_target_words * 1.6), base_target_words + 18):
            return False, "replace_local_too_long"

    if action == "insert_after":
        local_words = len(re.findall(r"\S+", local_text))
        if local_words > 36:
            return False, "insert_local_too_long"

    return True, "ok"


def call_fix_api(prompt: str, model: str, temperature: float, top_p: float, max_tokens: int, retries: int = 3) -> str:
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
        time.sleep(1.5 * (k + 1))
    if last_err is not None:
        raise last_err
    return ""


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


def process_one(item: Dict, model: str, temperature: float, top_p: float, max_tokens: int) -> Dict:
    question = str(item.get("question", "")).strip()
    existing_cot = extract_existing_cot(item)

    if not question or not existing_cot:
        raise ValueError("missing question or existing cot")

    base_steps = split_steps(existing_cot)
    if not base_steps:
        raise ValueError("cannot split existing cot")

    target_idx = choose_target_step_v31(base_steps)
    prompt = build_local_fix_prompt(question, base_steps, target_idx)

    raw = call_fix_api(
        prompt=prompt,
        model=model,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        retries=3,
    )

    parsed = parse_local_fix_json(raw)

    fallback = False
    reason = "ok"
    action = "keep"

    if parsed is None:
        final_steps = base_steps
        fallback = True
        reason = "bad_json"
        local_steps = []
    else:
        action, local_steps = parsed
        edited_steps = apply_local_edit(base_steps, target_idx, action, local_steps)
        ok, reason = quality_gate_v31(base_steps, edited_steps, target_idx, action, local_steps)
        if ok:
            final_steps = edited_steps
        else:
            final_steps = base_steps
            fallback = True

    fixed_cot = join_steps(final_steps)

    debug_info = {
        "version": "localfix_v31",
        "target_step_idx": target_idx,
        "target_step_1based": target_idx + 1,
        "action": action,
        "fallback": fallback,
        "reason": reason,
        "base_n_steps": len(base_steps),
        "final_n_steps": len(final_steps),
        "base_words": len(re.findall(r"\S+", join_steps(base_steps))),
        "final_words": len(re.findall(r"\S+", fixed_cot)),
    }

    return build_train_record(item, fixed_cot, debug_info)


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
        default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_localfix_v31.jsonl",
    )
    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_tokens", type=int, default=400)
    parser.add_argument("--num_workers", type=int, default=16)
    parser.add_argument("--flush_every", type=int, default=20)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output_jsonl), exist_ok=True)

    rows = load_jsonl(args.input_jsonl)
    done_ids = read_done_ids(args.output_jsonl)
    pending = [x for x in rows if str(x.get("sample_id", "")).strip() not in done_ids]

    print(f"Loaded rows: {len(rows)}")
    print(f"Already done: {len(done_ids)}")
    print(f"Pending: {len(pending)}")
    print(f"num_workers={args.num_workers}")

    buffer = []

    def flush():
        nonlocal buffer
        if buffer:
            append_jsonl(args.output_jsonl, buffer)
            buffer = []

    with ThreadPoolExecutor(max_workers=args.num_workers) as ex:
        futures = {
            ex.submit(process_one, item, args.model, args.temperature, args.top_p, args.max_tokens): item
            for item in pending
        }

        pbar = tqdm(total=len(pending), desc="Local step fix v3.1")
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