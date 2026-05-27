#gap_repro/refix_bad_fixcot_v1.py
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
                sid = str(obj.get("sample_id", "")).strip()
                if sid:
                    done.add(sid)
            except Exception:
                continue
    return done


def normalize_text(s: str) -> str:
    s = (s or "").replace("\r", "\n").strip()
    s = re.sub(r"\n{3,}", "\n\n", s)
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()


def extract_cot(item: Dict) -> str:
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


def build_index_by_sid(rows: List[Dict]) -> Dict[str, Dict]:
    out = {}
    for r in rows:
        sid = str(r.get("sample_id", "")).strip()
        if sid:
            out[sid] = r
    return out


def choose_target_step(steps: List[str], bad_reasons: List[str]) -> int:
    if not steps:
        return 0

    n = len(steps)
    boxed_issue = any(x in bad_reasons for x in ["lost_boxed", "boxed_changed"])
    anchor_issue = any(x in bad_reasons for x in ["lost_math_anchor"])
    repeat_issue = any(x in bad_reasons for x in ["repeated_lines", "repeated_tokens"])
    nofix_issue = any(x in bad_reasons for x in ["fallback_bad_json", "no_effective_fix"])

    scores = []
    for i, s in enumerate(steps):
        low = s.lower()
        words = len(re.findall(r"\S+", s))
        anchors = count_math_anchors(s)

        score = 0.0
        score += min(words / 35.0, 2.8)
        score += min(anchors / 4.0, 1.5)

        if "=" in s:
            score += 0.4

        if any(x in low for x in ["therefore", "thus", "hence", "so", "it follows"]):
            score += 0.8
        if any(x in low for x in ["obviously", "clearly", "directly", "immediately", "note that"]):
            score += 1.0

        pos_bonus = i / max(1, n - 1)
        score += 0.7 * pos_bonus

        if boxed_issue and i >= n - 2:
            score += 1.3
        if anchor_issue and anchors >= 2:
            score += 0.8
        if repeat_issue and words >= 18:
            score += 0.8
        if nofix_issue:
            score += 0.3

        scores.append(score)

    return max(range(len(steps)), key=lambda i: scores[i])


def build_refix_prompt(question: str, steps: List[str], target_idx: int, bad_reasons: List[str]) -> str:
    step_block = "\n".join([f"Step {i+1}: {s}" for i, s in enumerate(steps)])
    target_step = steps[target_idx]

    prev_text = "\n".join([f"Step {i+1}: {steps[i]}" for i in range(max(0, target_idx - 2), target_idx)])
    next_text = "\n".join([f"Step {i+1}: {steps[i]}" for i in range(target_idx + 1, min(len(steps), target_idx + 3))])

    if not prev_text.strip():
        prev_text = "(empty)"
    if not next_text.strip():
        next_text = "(empty)"

    reason_text = ", ".join(bad_reasons) if bad_reasons else "unknown"

    return f"""
You are re-fixing a previously bad local math chain-of-thought edit.

The previous fixed result was considered low quality for these reasons:
{reason_text}

Your job:
- repair only a LOCAL part of the existing solution,
- reduce hidden jumps,
- preserve equations / symbols / numbers,
- do NOT rewrite the whole solution,
- avoid repetition,
- keep the structure stable,
- if needed, make the final boxed answer explicit.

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

Return JSON only in this format:
{{
  "candidates": [
    {{
      "action": "replace",
      "new_steps": ["..."]
    }},
    {{
      "action": "insert_before",
      "new_steps": ["..."]
    }},
    {{
      "action": "insert_after",
      "new_steps": ["..."]
    }},
    {{
      "action": "append_final_anchor",
      "new_steps": ["Therefore the answer is \\boxed{{...}}."]
    }}
  ]
}}

Rules:
- Keep the edit local.
- Do not rewrite unrelated parts.
- Do not output the whole solution.
- Usually keep new_steps short.
- Preserve mathematical anchors.
- Avoid repeated phrases and repeated lines.
- Prefer minimal but real improvement.
- If the issue is around the final answer, make the final boxed answer explicit.
""".strip()


def parse_candidates_json(raw: str) -> List[Tuple[str, List[str]]]:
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

    cands = obj.get("candidates", [])
    if not isinstance(cands, list):
        return []

    out = []
    for c in cands:
        if not isinstance(c, dict):
            continue
        action = str(c.get("action", "")).strip()
        new_steps = c.get("new_steps", [])
        if action not in {"replace", "insert_before", "insert_after", "append_final_anchor"}:
            continue
        if not isinstance(new_steps, list):
            continue

        cleaned = []
        for s in new_steps:
            s = normalize_text(str(s))
            if s:
                cleaned.append(s)

        if cleaned:
            out.append((action, cleaned))

    uniq = []
    seen = set()
    for action, new_steps in out:
        key = (action, tuple(new_steps))
        if key in seen:
            continue
        seen.add(key)
        uniq.append((action, new_steps))

    return uniq


def apply_local_edit(steps: List[str], target_idx: int, action: str, new_steps: List[str]) -> List[str]:
    steps = steps[:]

    if action == "replace":
        return steps[:target_idx] + new_steps + steps[target_idx + 1:]

    if action == "insert_before":
        return steps[:target_idx] + new_steps + steps[target_idx:]

    if action == "insert_after":
        return steps[:target_idx + 1] + new_steps + steps[target_idx + 1:]

    if action == "append_final_anchor":
        return steps + new_steps

    return steps


def restore_boxed_if_needed(base_text: str, new_text: str) -> str:
    if has_boxed(new_text):
        return new_text
    old_box = extract_last_boxed(base_text)
    if not old_box:
        return new_text

    lines = [x.strip() for x in new_text.split("\n") if x.strip()]
    if not lines:
        return new_text

    lines[-1] = lines[-1] + f" Therefore the answer is \\boxed{{{old_box}}}."
    return join_steps(lines)


def line_repeat_ratio(text: str) -> float:
    lines = [x.strip() for x in text.split("\n") if x.strip()]
    if not lines:
        return 0.0
    from collections import Counter
    cnt = Counter(lines)
    repeated = sum(v for v in cnt.values() if v >= 2)
    return repeated / max(1, len(lines))


def token_repeat_ratio(text: str) -> float:
    toks = re.findall(r"[A-Za-z0-9_\\]+", (text or "").lower())
    if not toks:
        return 0.0
    from collections import Counter
    cnt = Counter(toks)
    repeated = sum(v for _, v in cnt.items() if v >= 4)
    return repeated / max(1, len(toks))


def quality_gate(base_steps: List[str], new_steps: List[str]) -> Tuple[bool, str]:
    if not new_steps:
        return False, "empty"

    base_text = join_steps(base_steps)
    new_text = join_steps(new_steps)

    if not new_text.strip():
        return False, "blank"

    base_words = len(re.findall(r"\S+", base_text))
    new_words = len(re.findall(r"\S+", new_text))

    if new_words > max(int(base_words * 1.15), base_words + 40):
        return False, "too_long"

    if len(new_steps) > len(base_steps) + 3:
        return False, "too_many_steps"

    base_anchor = count_math_anchors(base_text)
    new_anchor = count_math_anchors(new_text)
    if base_anchor >= 3 and new_anchor < max(1, int(base_anchor * 0.55)):
        return False, "lost_math_anchor"

    if has_boxed(base_text) and not has_boxed(new_text):
        return False, "lost_boxed"

    if line_repeat_ratio(new_text) > 0.30:
        return False, "repeated_lines"

    if token_repeat_ratio(new_text) > 0.24:
        return False, "repeated_tokens"

    return True, "ok"


def heuristic_score(base_steps: List[str], cand_steps: List[str], action: str, bad_reasons: List[str]) -> float:
    base_text = join_steps(base_steps)
    cand_text = join_steps(cand_steps)

    base_words = len(re.findall(r"\S+", base_text))
    cand_words = len(re.findall(r"\S+", cand_text))
    base_anchor = count_math_anchors(base_text)
    cand_anchor = count_math_anchors(cand_text)

    score = 0.0

    if base_anchor > 0:
        score += min(cand_anchor / base_anchor, 1.2) * 2.0

    if has_boxed(base_text) and has_boxed(cand_text):
        score += 1.2
    elif (not has_boxed(base_text)) and has_boxed(cand_text):
        score += 0.8

    ratio = cand_words / max(1, base_words)
    if ratio <= 1.06:
        score += 1.1
    elif ratio <= 1.12:
        score += 0.7
    elif ratio <= 1.18:
        score += 0.2
    else:
        score -= 1.0

    if action == "replace":
        score += 0.8
    elif action == "insert_after":
        score += 0.6
    elif action == "insert_before":
        score += 0.5
    elif action == "append_final_anchor":
        score += 0.4

    rep_pen = 3.0 * line_repeat_ratio(cand_text) + 2.0 * token_repeat_ratio(cand_text)
    score -= rep_pen

    if "lost_boxed" in bad_reasons and has_boxed(cand_text):
        score += 1.2
    if "lost_math_anchor" in bad_reasons and cand_anchor >= max(2, int(base_anchor * 0.7)):
        score += 1.0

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
                time.sleep(min(8.0, 1.2 * (2 ** k)))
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


def process_one(bad_item: Dict, orig_by_sid: Dict[str, Dict], model: str, temperature: float, top_p: float, max_tokens: int) -> Dict:
    sid = str(bad_item.get("sample_id", "")).strip()
    if not sid:
        raise ValueError("missing sample_id")

    orig_item = orig_by_sid.get(sid)
    if orig_item is None:
        raise ValueError(f"sample_id not found in original jsonl: {sid}")

    question = str(orig_item.get("question", "")).strip()
    existing_cot = extract_cot(orig_item)
    if not question or not existing_cot:
        raise ValueError("missing question or existing cot")

    base_steps = split_steps(existing_cot)
    if not base_steps:
        raise ValueError("cannot split existing cot")

    qc = bad_item.get("quality_check", {})
    bad_reasons = qc.get("reasons", []) if isinstance(qc, dict) else []
    if not isinstance(bad_reasons, list):
        bad_reasons = []

    target_idx = choose_target_step(base_steps, bad_reasons)
    prompt = build_refix_prompt(question, base_steps, target_idx, bad_reasons)

    raw = call_fix_api(
        prompt=prompt,
        model=model,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        retries=6,
    )

    parsed = parse_candidates_json(raw)

    fallback = False
    reason = "ok"
    action = "keep"
    best_score = -1e9
    final_steps = base_steps

    if not parsed:
        fallback = True
        reason = "bad_json"
    else:
        for cand_action, local_steps in parsed:
            edited_steps = apply_local_edit(base_steps, target_idx, cand_action, local_steps)
            edited_text = restore_boxed_if_needed(join_steps(base_steps), join_steps(edited_steps))
            edited_steps2 = split_steps(edited_text)

            ok, gate_reason = quality_gate(base_steps, edited_steps2)
            if not ok:
                continue

            sc = heuristic_score(base_steps, edited_steps2, cand_action, bad_reasons)
            if sc > best_score:
                best_score = sc
                final_steps = edited_steps2
                action = cand_action
                reason = "ok"

        if best_score < -1e8:
            fallback = True
            reason = "all_candidates_rejected"
            final_steps = base_steps

    fixed_cot = join_steps(final_steps)

    debug_info = {
        "target_step_idx": target_idx,
        "target_step_1based": target_idx + 1,
        "action": action,
        "fallback": fallback,
        "reason": reason,
        "bad_reasons_from_prev_filter": bad_reasons,
        "n_candidates": len(parsed),
        "best_score": best_score if best_score > -1e8 else None,
        "base_n_steps": len(base_steps),
        "final_n_steps": len(final_steps),
        "base_words": len(re.findall(r"\S+", join_steps(base_steps))),
        "final_words": len(re.findall(r"\S+", fixed_cot)),
        "refix_round": "bad_only_v1",
    }

    return build_train_record(orig_item, fixed_cot, debug_info)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bad_jsonl", type=str, required=True)
    parser.add_argument("--orig_jsonl", type=str, required=True)
    parser.add_argument("--output_jsonl", type=str, required=True)
    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_tokens", type=int, default=600)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--flush_every", type=int, default=10)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output_jsonl), exist_ok=True)

    bad_rows = load_jsonl(args.bad_jsonl)
    orig_rows = load_jsonl(args.orig_jsonl)
    done_ids = read_done_ids(args.output_jsonl)

    orig_by_sid = build_index_by_sid(orig_rows)
    pending = [x for x in bad_rows if str(x.get("sample_id", "")).strip() not in done_ids]

    print(f"Loaded bad rows: {len(bad_rows)}")
    print(f"Already re-fixed: {len(done_ids)}")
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
            ex.submit(
                process_one,
                item,
                orig_by_sid,
                args.model,
                args.temperature,
                args.top_p,
                args.max_tokens,
            ): item
            for item in pending
        }

        pbar = tqdm(total=len(pending), desc="Re-fix bad COT v1")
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