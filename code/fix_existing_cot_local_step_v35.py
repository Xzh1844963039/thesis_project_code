#gap_repro/fix_existing_cot_local_step_v35.py
import argparse
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from difflib import SequenceMatcher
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
    s = re.sub(r"[ \t]+", " ", s)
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


def choose_target_step_v35(steps: List[str]) -> int:
    """
    v3.5:
    - 保留 v3 的“长/密/跳步”启发
    - 额外优先 strategy-like step
    - 额外优先最后 1~2 步（final anchor）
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

        # v3 原有核心：长、密、推导浓缩
        score += min(words / 40.0, 2.4)
        if anchors >= 3:
            score += 1.0
        if "=" in s:
            score += 0.6

        if any(x in low for x in ["therefore", "thus", "hence", "so", "it follows"]):
            score += 0.9
        if any(x in low for x in ["obviously", "clearly", "directly", "immediately"]):
            score += 1.0

        # 新增：strategy-like signal
        if any(x in low for x in ["let ", "set ", "substitute", "factor", "rewrite", "rearrange", "reduce"]):
            score += 1.2

        # 最后两步优先级稍抬高，方便补 final anchor
        if i >= max(0, n - 2):
            score += 0.8

        # 中后段更容易有跳步
        pos_bonus = i / max(1, n - 1)
        score += 0.7 * pos_bonus

        # 最后一步若没有 boxed，更值得修
        if i == n - 1 and not has_boxed(s):
            score += 0.8

        scores.append(score)

    return max(range(len(steps)), key=lambda i: scores[i])


def build_local_fix_prompt_v35(question: str, steps: List[str], target_idx: int) -> str:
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
- make one key method or transition slightly clearer if useful,
- preserve the original structure,
- preserve equations / numbers / symbols,
- do NOT rewrite the whole solution.

You must only operate locally around the target step.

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

1) replace the target step with a slightly clearer local version:
{{
  "action": "replace",
  "new_steps": ["..."]
}}

2) insert exactly one short bridge step after the target step:
{{
  "action": "insert_after",
  "new_steps": ["..."]
}}

3) append a short final answer anchor only if the ending is weak or the boxed answer is missing:
{{
  "action": "append_final_anchor",
  "new_steps": ["Therefore the answer is \\boxed{{...}}."]
}}

Rules:
- Keep the edit local.
- Do not rewrite unrelated parts.
- Do not output the whole solution.
- Usually keep new_steps short.
- Preserve mathematical anchors.
- Prefer real reasoning value over paraphrase-only edits.
- If the solution is already mostly fine, make only a very small improvement.
""".strip()


def parse_local_fix_json_v35(raw: str) -> Optional[Tuple[str, List[str]]]:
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

    if action not in {"replace", "insert_after", "append_final_anchor"}:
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


def apply_local_edit_v35(steps: List[str], target_idx: int, action: str, new_steps: List[str]) -> List[str]:
    steps = steps[:]
    if action == "replace":
        return steps[:target_idx] + new_steps + steps[target_idx + 1:]
    if action == "insert_after":
        return steps[:target_idx + 1] + new_steps + steps[target_idx + 1:]
    if action == "append_final_anchor":
        return steps + new_steps
    return steps


def restore_boxed_if_needed(base_steps: List[str], new_steps: List[str]) -> List[str]:
    base_text = join_steps(base_steps)
    new_text = join_steps(new_steps)

    if has_boxed(new_text):
        return new_steps

    old_box = extract_last_boxed(base_text)
    if not old_box:
        return new_steps

    # 仅当原始有 boxed 且新版本没有时，轻微补回
    lines = [x.strip() for x in new_text.split("\n") if x.strip()]
    if not lines:
        return new_steps

    if "\\boxed{" not in lines[-1]:
        lines[-1] = lines[-1] + f" Therefore the answer is \\boxed{{{old_box}}}."
    return split_steps("\n".join(lines))


def is_near_noop(base_steps: List[str], new_steps: List[str], action: str) -> bool:
    base_text = join_steps(base_steps)
    new_text = join_steps(new_steps)

    sim = SequenceMatcher(None, base_text, new_text).ratio()

    # append_final_anchor 本来改动就小，阈值放宽
    if action == "append_final_anchor":
        return sim > 0.99

    return sim > 0.985


def line_repeat_ratio(text: str) -> float:
    lines = [x.strip() for x in text.split("\n") if x.strip()]
    if not lines:
        return 0.0
    cnt = {}
    for x in lines:
        cnt[x] = cnt.get(x, 0) + 1
    repeated = sum(v for v in cnt.values() if v >= 2)
    return repeated / max(1, len(lines))


def quality_gate_v35(base_steps: List[str], new_steps: List[str], action: str) -> Tuple[bool, str]:
    if not new_steps:
        return False, "empty"

    base_text = join_steps(base_steps)
    new_text = join_steps(new_steps)

    if not new_text.strip():
        return False, "blank"

    base_words = len(re.findall(r"\S+", base_text))
    new_words = len(re.findall(r"\S+", new_text))

    # 比 v3 略微放宽一点，但仍然控制膨胀
    if new_words > max(int(base_words * 1.15), base_words + 38):
        return False, "too_long"

    # 限制 step 数膨胀
    if len(new_steps) > len(base_steps) + 2:
        return False, "too_many_steps"

    # 数学锚点不能掉太多
    base_anchor = count_math_anchors(base_text)
    new_anchor = count_math_anchors(new_text)
    if base_anchor >= 3 and new_anchor < max(1, int(base_anchor * 0.55)):
        return False, "lost_math_anchor"

    # 原来有 boxed，不能丢
    if has_boxed(base_text) and not has_boxed(new_text):
        return False, "lost_boxed"

    # 不要纯没改动
    if is_near_noop(base_steps, new_steps, action):
        return False, "near_noop"

    # 不要明显重复
    if line_repeat_ratio(new_text) > 0.30:
        return False, "repeated_lines"

    return True, "ok"


def heuristic_score_v35(base_steps: List[str], cand_steps: List[str], action: str, target_idx: int) -> float:
    """
    越大越好：
    - 保留 anchor
    - 不要太长
    - 稍偏好 strategy-like / final anchor 的真实增益
    """
    base_text = join_steps(base_steps)
    cand_text = join_steps(cand_steps)

    base_words = len(re.findall(r"\S+", base_text))
    cand_words = len(re.findall(r"\S+", cand_text))
    base_anchor = count_math_anchors(base_text)
    cand_anchor = count_math_anchors(cand_text)

    score = 0.0

    # anchor preserve
    if base_anchor > 0:
        score += min(cand_anchor / base_anchor, 1.2) * 2.0

    # boxed 保留/增强
    if has_boxed(base_text) and has_boxed(cand_text):
        score += 1.0
    elif (not has_boxed(base_text)) and has_boxed(cand_text):
        score += 0.8

    # 长度不要膨胀太多
    ratio = cand_words / max(1, base_words)
    if ratio <= 1.05:
        score += 1.0
    elif ratio <= 1.12:
        score += 0.6
    elif ratio <= 1.18:
        score += 0.2
    else:
        score -= 0.7

    # 动作偏好：replace > insert_after > append_final_anchor
    if action == "replace":
        score += 0.8
    elif action == "insert_after":
        score += 0.7
    elif action == "append_final_anchor":
        score += 0.55
        if target_idx >= max(0, len(base_steps) - 2):
            score += 0.35

    # 轻度奖励 solver-like signal，但不要太重
    low = cand_text.lower()
    if any(x in low for x in ["because", "so that", "rewrite", "substitute", "factor", "reduce"]):
        score += 0.5
    if "therefore the answer is" in low or "thus the answer is" in low:
        score += 0.4

    return score


def call_fix_api(prompt: str, model: str, temperature: float, top_p: float, max_tokens: int, retries: int = 6) -> str:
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
            msg = str(e).lower()
            if ("429" in msg) or ("rate limit" in msg) or ("ratelimit" in msg):
                time.sleep(min(10.0, 1.2 * (2 ** k)))
                continue
        time.sleep(1.2 * (k + 1))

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

    target_idx = choose_target_step_v35(base_steps)
    prompt = build_local_fix_prompt_v35(question, base_steps, target_idx)

    raw = call_fix_api(
        prompt=prompt,
        model=model,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        retries=6,
    )

    parsed = parse_local_fix_json_v35(raw)

    fallback = False
    reason = "ok"
    action = "keep"
    best_score = None

    if parsed is None:
        final_steps = base_steps
        fallback = True
        reason = "bad_json"
    else:
        action, local_steps = parsed
        edited_steps = apply_local_edit_v35(base_steps, target_idx, action, local_steps)
        edited_steps = restore_boxed_if_needed(base_steps, edited_steps)

        ok, reason = quality_gate_v35(base_steps, edited_steps, action)
        if ok:
            final_steps = edited_steps
            best_score = heuristic_score_v35(base_steps, edited_steps, action, target_idx)
        else:
            final_steps = base_steps
            fallback = True

    fixed_cot = join_steps(final_steps)

    debug_info = {
        "target_step_idx": target_idx,
        "target_step_1based": target_idx + 1,
        "action": action,
        "fallback": fallback,
        "reason": reason,
        "best_score": best_score,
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
        default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_localfix_v35.jsonl",
    )
    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_tokens", type=int, default=440)
    parser.add_argument("--num_workers", type=int, default=12)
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

        pbar = tqdm(total=len(pending), desc="Local step fix v3.5")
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