#gap_repro/fix_existing_cot_local_step_v3_safeplus.py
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


def restore_boxed_if_needed(base_text: str, new_text: str) -> str:
    if has_boxed(base_text) and (not has_boxed(new_text)):
        boxed = extract_last_boxed(base_text)
        if boxed:
            new_text = new_text.rstrip()
            if not new_text.endswith("."):
                new_text += "\n"
            new_text += f"\nTherefore, the final answer is \\boxed{{{boxed}}}."
    return normalize_text(new_text)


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


# -----------------------------
# target step selection
# -----------------------------
JUMP_CUES = [
    "therefore", "thus", "hence", "so", "it follows",
    "obviously", "clearly", "directly", "immediately"
]


def step_score_v3_safeplus(step: str, idx: int, n_steps: int) -> float:
    words = len(re.findall(r"\S+", step))
    anchors = count_math_anchors(step)
    low = step.lower()

    score = 0.0

    # 原 v3 的主体风格：长、公式密、压缩词、中后段
    score += min(words / 40.0, 2.5)
    if anchors >= 3:
        score += 1.0
    if "=" in step:
        score += 0.6

    if any(x in low for x in ["therefore", "thus", "hence", "so", "it follows"]):
        score += 0.8
    if any(x in low for x in ["obviously", "clearly", "directly", "immediately"]):
        score += 1.0

    if idx >= max(1, n_steps // 2):
        score += 0.5

    # safeplus：不要总去碰最后收束步
    if idx == n_steps - 1:
        score -= 1.4
    if idx == n_steps - 2:
        score -= 0.25

    if "\\boxed" in step:
        score -= 1.8

    if any(x in low for x in ["the answer is", "thus the answer", "therefore the answer", "hence the answer"]):
        score -= 1.2

    if words <= 6:
        score -= 0.8

    return score


def choose_target_step_safeplus(base_steps: List[str]) -> int:
    if not base_steps:
        return 0

    scored = []
    n = len(base_steps)
    for i, s in enumerate(base_steps):
        scored.append((step_score_v3_safeplus(s, i, n), i))

    scored.sort(reverse=True)
    topk = scored[:2] if len(scored) >= 2 else scored

    # 如果 top1 比 top2 强很多，直接用 top1
    if len(topk) == 1:
        return topk[0][1]
    if topk[0][0] - topk[1][0] >= 0.8:
        return topk[0][1]

    # 否则偏向更中段、非结尾、符号更密的一步
    cand_idxs = [x[1] for x in topk]
    best_idx = cand_idxs[0]
    best_aux = -1e9
    for idx in cand_idxs:
        s = base_steps[idx]
        aux = 0.0
        aux += count_math_anchors(s) * 0.2
        aux += min(len(re.findall(r"\S+", s)) / 20.0, 1.5)
        if idx < len(base_steps) - 1:
            aux += 0.3
        if idx == len(base_steps) - 1:
            aux -= 2.0
        if "\\boxed" in s:
            aux -= 2.0
        if aux > best_aux:
            best_aux = aux
            best_idx = idx

    return best_idx


# -----------------------------
# prompt
# -----------------------------
def build_local_fix_prompt_safeplus(question: str, steps: List[str], target_idx: int) -> str:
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

Important preference:
- Prefer inserting ONE short bridge step after the target step.
- Only use replace when the target step itself is too compressed to keep.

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

1) insert exactly one bridge step after the target step:
{{
  "action": "insert_after",
  "new_steps": ["..."]
}}

2) replace the target step with one clearer local step:
{{
  "action": "replace",
  "new_steps": ["..."]
}}

Rules:
- Keep the edit local.
- Do not rewrite unrelated parts.
- Do not output the whole solution.
- Usually keep new_steps short.
- Preserve mathematical anchors.
- Prefer bridge insertion over rewriting.
""".strip()


# -----------------------------
# parser
# -----------------------------
def parse_local_fix_json_safeplus(raw: str) -> Optional[Tuple[str, List[str]]]:
    txt = (raw or "").strip()
    if not txt:
        return None

    # 优先标准 JSON
    m = re.search(r"\{[\s\S]*\}", txt)
    if m:
        txt_json = m.group(0)
        try:
            obj = json.loads(txt_json)
            action = str(obj.get("action", "")).strip()
            new_steps = obj.get("new_steps", [])
            if action in {"replace", "insert_after"} and isinstance(new_steps, list):
                cleaned = [normalize_text(str(x)) for x in new_steps if normalize_text(str(x))]
                if cleaned:
                    return action, cleaned
        except Exception:
            pass

    # 容错 1：action: xxx / new_steps: [...]
    action_m = re.search(r'"?action"?\s*[:=]\s*"?(insert_after|replace)"?', txt, flags=re.I)
    if action_m:
        action = action_m.group(1)
        arr_m = re.search(r'"?new_steps"?\s*[:=]\s*\[([\s\S]*?)\]', txt, flags=re.I)
        if arr_m:
            inner = arr_m.group(1)
            parts = re.findall(r'"([\s\S]*?)"', inner)
            cleaned = [normalize_text(x) for x in parts if normalize_text(x)]
            if cleaned:
                return action, cleaned

    # 容错 2：如果明显是一段短桥接文本，就默认 insert_after
    plain = normalize_text(raw)
    if plain:
        # 去掉可能的 action 行
        plain2 = re.sub(r'^\s*(action|new_steps)\s*[:=].*$', '', plain, flags=re.I | re.M).strip()
        if plain2 and len(re.findall(r"\S+", plain2)) <= 40:
            if not plain2.startswith("{") and not plain2.endswith("}"):
                return "insert_after", [plain2]

    return None


# -----------------------------
# local edit
# -----------------------------
def apply_local_edit(base_steps: List[str], target_idx: int, action: str, local_steps: List[str]) -> List[str]:
    if action == "insert_after":
        return base_steps[:target_idx + 1] + local_steps + base_steps[target_idx + 1:]
    elif action == "replace":
        return base_steps[:target_idx] + local_steps + base_steps[target_idx + 1:]
    return base_steps


# -----------------------------
# quality gate
# -----------------------------
def quality_gate_safeplus(base_steps: List[str], edited_steps: List[str], action: str, target_idx: int, local_steps: List[str]) -> Tuple[bool, str]:
    base_text = join_steps(base_steps)
    new_text = join_steps(edited_steps)

    if not new_text.strip():
        return False, "blank"

    base_words = len(re.findall(r"\S+", base_text))
    new_words = len(re.findall(r"\S+", new_text))

    # 保留 v3 级别的全局约束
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

    # safeplus：更鼓励短 bridge，弱化 replace
    target_step = base_steps[target_idx]
    local_text = join_steps(local_steps)
    overlap = local_anchor_overlap(target_step, local_text)

    if action == "insert_after":
        # bridge 只要不太离谱，宽松一点
        if len(re.findall(r"\S+", local_text)) > 28:
            return False, "insert_local_too_long"
        if overlap < 0.20:
            return False, "local_anchor_too_low"
        return True, "ok"

    if action == "replace":
        # replace 更严格，避免改飞
        if overlap < 0.45:
            return False, "local_anchor_too_low"
        target_words = len(re.findall(r"\S+", target_step))
        local_words = len(re.findall(r"\S+", local_text))
        if local_words > max(int(target_words * 1.45), target_words + 14):
            return False, "replace_local_too_long"
        return True, "ok"

    return False, "bad_action"


# -----------------------------
# API
# -----------------------------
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


# -----------------------------
# output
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


# -----------------------------
# main process
# -----------------------------
def process_one(item: Dict, model: str, temperature: float, top_p: float, max_tokens: int) -> Dict:
    question = str(item.get("question", "")).strip()
    existing_cot = extract_existing_cot(item)

    if not question or not existing_cot:
        raise ValueError("missing question or existing cot")

    base_steps = split_steps(existing_cot)
    if not base_steps:
        raise ValueError("cannot split existing cot")

    target_idx = choose_target_step_safeplus(base_steps)
    prompt = build_local_fix_prompt_safeplus(question, base_steps, target_idx)

    raw = call_fix_api(
        prompt=prompt,
        model=model,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        retries=6,
    )

    parsed = parse_local_fix_json_safeplus(raw)

    fallback = False
    reason = "ok"
    action = "keep"

    if parsed is None:
        final_steps = base_steps
        fallback = True
        reason = "bad_json"
    else:
        action, local_steps = parsed

        # 强偏向 insert_after：如果 replace 很弱且内容短，就转成 insert_after
        if action == "replace":
            local_text = join_steps(local_steps)
            if len(re.findall(r"\S+", local_text)) <= 24 and local_anchor_overlap(base_steps[target_idx], local_text) >= 0.35:
                action = "insert_after"

        edited_steps = apply_local_edit(base_steps, target_idx, action, local_steps)
        edited_text = restore_boxed_if_needed(join_steps(base_steps), join_steps(edited_steps))
        edited_steps = split_steps(edited_text)

        ok, reason = quality_gate_safeplus(base_steps, edited_steps, action, target_idx, local_steps)
        if ok:
            final_steps = edited_steps
        else:
            final_steps = base_steps
            fallback = True

    fixed_cot = join_steps(final_steps)

    debug_info = {
        "version": "v3_safeplus",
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


# -----------------------------
# main
# -----------------------------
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
        default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_localfix_v3_safeplus.jsonl",
    )
    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_tokens", type=int, default=400)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--flush_every", type=int, default=20)
    parser.add_argument("--sleep_between_submits", type=float, default=0.0)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output_jsonl), exist_ok=True)

    rows = load_jsonl(args.input_jsonl)
    done_ids = read_done_ids(args.output_jsonl)
    pending = [x for x in rows if str(x.get("sample_id", "")).strip() not in done_ids]

    print(f"Loaded rows: {len(rows)}")
    print(f"Already done: {len(done_ids)}")
    print(f"Pending: {len(pending)}")
    print(f"num_workers={args.num_workers}")

    buffer: List[Dict] = []

    def flush():
        nonlocal buffer
        if buffer:
            append_jsonl(args.output_jsonl, buffer)
            buffer = []

    with ThreadPoolExecutor(max_workers=args.num_workers) as ex:
        futures = {}
        for item in pending:
            fut = ex.submit(process_one, item, args.model, args.temperature, args.top_p, args.max_tokens)
            futures[fut] = item
            if args.sleep_between_submits > 0:
                time.sleep(args.sleep_between_submits)

        pbar = tqdm(total=len(pending), desc="Local step fix v3 safeplus")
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