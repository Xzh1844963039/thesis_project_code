#gap_repro/generate_v8_student_signal_minfix.py
import argparse
import json
import os
import random
import re
import time
from pathlib import Path
from typing import List, Dict, Any, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from openai import OpenAI
from tqdm import tqdm


SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str, rows: List[Dict[str, Any]]):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def extract_last_boxed(text: str) -> str:
    for key in [r"\boxed{", r"\fbox{"]:
        idx = text.rfind(key)
        if idx == -1:
            continue
        start = idx + len(key)
        depth = 1
        i = start
        while i < len(text):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    return text[idx:i + 1]
            i += 1
    return ""


def split_cot_steps(answer: str) -> List[str]:
    text = (answer or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []

    # 优先按空行切
    parts = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]

    # 如果空行太少，再按句子/换行切
    if len(parts) <= 2:
        raw_lines = [x.strip() for x in text.split("\n") if x.strip()]
        parts = []
        for line in raw_lines:
            if len(line) > 260:
                sents = re.split(r"(?<=[.!?。])\s+", line)
                parts.extend([s.strip() for s in sents if s.strip()])
            else:
                parts.append(line)

    # 合并过短 step，避免切得太碎
    merged = []
    buf = ""
    for p in parts:
        if not buf:
            buf = p
        elif len(buf) < 80:
            buf = buf + " " + p
        else:
            merged.append(buf.strip())
            buf = p
    if buf:
        merged.append(buf.strip())

    # 去重
    out = []
    seen = set()
    for s in merged:
        key = re.sub(r"\s+", " ", s).strip().lower()
        if key and key not in seen:
            out.append(s)
            seen.add(key)
    return out


def build_chat_text(tokenizer, question: str, answer_prefix: str = "", add_assistant_answer: bool = True) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Question: {question.strip()}"},
    ]
    if add_assistant_answer:
        messages.append({"role": "assistant", "content": answer_prefix})
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    else:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def score_step(
    model,
    tokenizer,
    question: str,
    prefix_steps: List[str],
    step_text: str,
    max_model_len: int = 4096,
) -> Dict[str, float]:
    prefix_answer = "Answer:\n" + "\n\n".join(prefix_steps).strip()
    if prefix_answer.strip() == "Answer:":
        prefix_answer = "Answer:\n"

    prefix_text = build_chat_text(tokenizer, question, prefix_answer, add_assistant_answer=True)
    step_text = step_text.strip()

    prefix_ids = tokenizer(prefix_text, add_special_tokens=False).input_ids
    step_ids = tokenizer(step_text, add_special_tokens=False).input_ids

    if len(step_ids) == 0:
        return {
            "step_nll": 0.0,
            "step_ppl": 1.0,
            "avg_margin": 1.0,
            "num_tokens": 0,
            "density": 0.0,
        }

    input_ids = prefix_ids + step_ids
    if len(input_ids) > max_model_len:
        # 保尾，保证当前 step 在上下文里
        overflow = len(input_ids) - max_model_len
        prefix_ids = prefix_ids[overflow:] if overflow < len(prefix_ids) else []
        input_ids = prefix_ids + step_ids

    input_tensor = torch.tensor([input_ids], dtype=torch.long, device=model.device)
    outputs = model(input_ids=input_tensor)
    logits = outputs.logits[0]

    start = len(input_ids) - len(step_ids)
    losses = []
    margins = []

    for pos in range(start, len(input_ids)):
        if pos == 0:
            continue
        target = input_tensor[0, pos]
        logit = logits[pos - 1]
        log_probs = F.log_softmax(logit, dim=-1)
        nll = -log_probs[target].item()
        losses.append(nll)

        top2 = torch.topk(F.softmax(logit, dim=-1), k=2).values
        margin = (top2[0] - top2[1]).item()
        margins.append(margin)

    mean_nll = sum(losses) / max(len(losses), 1)
    mean_margin = sum(margins) / max(len(margins), 1)

    formula_count = step_text.count("=") + step_text.count("\\frac") + step_text.count("\\sqrt") + step_text.count("^")
    digit_count = len(re.findall(r"\d", step_text))
    density = (formula_count * 2 + digit_count * 0.2) / max(len(step_text), 1)

    return {
        "step_nll": float(mean_nll),
        "step_ppl": float(min(1e6, pow(2.718281828, mean_nll))),
        "avg_margin": float(mean_margin),
        "num_tokens": int(len(step_ids)),
        "density": float(density),
    }


def compute_risk(score: Dict[str, float], step_idx: int, num_steps: int, step_text: str) -> float:
    nll = score["step_nll"]
    margin = score["avg_margin"]
    density = score["density"]
    tok = score["num_tokens"]

    pos_ratio = step_idx / max(num_steps - 1, 1)
    late_weight = 1.0 + 0.35 * pos_ratio

    margin_risk = max(0.0, 0.25 - margin) * 4.0
    length_risk = min(tok / 120.0, 1.5)

    has_final = 1.0 if ("boxed" in step_text or "final answer" in step_text.lower() or "therefore" in step_text.lower()) else 0.0
    final_anchor_weight = 0.4 if pos_ratio > 0.7 and has_final else 0.0

    risk = late_weight * (
        1.0 * nll
        + 0.7 * margin_risk
        + 0.8 * density
        + 0.25 * length_risk
        + final_anchor_weight
    )
    return float(risk)


def make_teacher_prompt(question: str, steps: List[str], selected: List[Dict[str, Any]], boxed: str) -> str:
    numbered = "\n".join([f"[{i}] {s}" for i, s in enumerate(steps)])
    selected_text = "\n".join(
        [
            f"- step [{x['idx']}], risk={x['risk']:.4f}, nll={x['score']['step_nll']:.4f}, margin={x['score']['avg_margin']:.4f}\n  original: {steps[x['idx']]}"
            for x in selected
        ]
    )

    return f"""
You are editing a math chain-of-thought for training a small 1.5B student model.

Goal:
Make only the selected difficult steps easier for the student model to learn.
Do NOT rewrite the whole solution.
Do NOT change the final answer.
Do NOT make the solution much longer.
Keep the original style as much as possible.

Allowed edits:
1. bridge_insert: add a short missing explanation between two steps.
2. step_split: split one dense step into two simpler steps.
3. var_clarify: clarify variables or references.
4. local_simplify: make a locally dense formula step easier to follow.
5. answer_anchor: make the final boxed answer clearer if needed.

Strict rules:
- Only edit the selected risky steps.
- Preserve the mathematical meaning.
- Preserve the final boxed answer.
- Avoid long extra explanations.
- The revised answer should still be a complete CoT solution.
- Return JSON only.

Question:
{question}

Original steps:
{numbered}

Selected risky steps based on 1.5B student-model signals:
{selected_text}

Original final boxed answer:
{boxed}

Return JSON in this format:
{{
  "revised_answer": "...",
  "edit_summary": [
    {{"step": 2, "operation": "bridge_insert", "reason": "..."}}
  ]
}}
""".strip()


def call_gpt4omini(client, model_name: str, prompt: str, max_retries: int = 4) -> str:
    last_err = None
    for retry in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": "You are a careful mathematical reasoning editor. Return valid JSON only."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                top_p=1.0,
                max_tokens=1800,
            )
            return resp.choices[0].message.content
        except Exception as e:
            last_err = e
            time.sleep(2 + retry * 3)
    raise RuntimeError(f"GPT call failed: {last_err}")


def parse_json_response(text: str) -> Dict[str, Any]:
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass

    m = re.search(r"\{.*\}", text, flags=re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass

    return {"revised_answer": "", "edit_summary": [{"step": -1, "operation": "parse_failed", "reason": text[:500]}]}


@torch.no_grad()
def score_full_answer_nll(model, tokenizer, question: str, answer: str, max_model_len: int = 4096) -> float:
    prompt_messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Question: {question.strip()}"},
    ]
    full_messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Question: {question.strip()}"},
        {"role": "assistant", "content": f"Answer: {answer.strip()}"},
    ]

    prompt_ids = tokenizer.apply_chat_template(prompt_messages, tokenize=True, add_generation_prompt=True)
    full_ids = tokenizer.apply_chat_template(full_messages, tokenize=True, add_generation_prompt=False)

    if len(full_ids) > max_model_len:
        full_ids = full_ids[:max_model_len]

    if len(full_ids) <= len(prompt_ids) + 1:
        return 999.0

    input_tensor = torch.tensor([full_ids], dtype=torch.long, device=model.device)
    outputs = model(input_ids=input_tensor)
    logits = outputs.logits[0]

    losses = []
    start = min(len(prompt_ids), len(full_ids) - 1)
    for pos in range(start, len(full_ids)):
        if pos == 0:
            continue
        target = input_tensor[0, pos]
        log_probs = F.log_softmax(logits[pos - 1], dim=-1)
        losses.append(-log_probs[target].item())

    return float(sum(losses) / max(len(losses), 1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_jsonl", type=str, required=True)
    parser.add_argument("--output_jsonl", type=str, required=True)
    parser.add_argument("--report_json", type=str, required=True)
    parser.add_argument("--student_model", type=str, default="/data/xzh/models/Qwen2.5-Math-1.5B")
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top_k", type=int, default=2)
    parser.add_argument("--max_model_len", type=int, default=4096)
    parser.add_argument("--gpt_model", type=str, default="gpt-4o-mini")
    parser.add_argument("--base_url", type=str, default=os.environ.get("OPENAI_BASE_URL", "https://api.ai-gaochao.cn/v1"))
    parser.add_argument("--api_key", type=str, default=os.environ.get("OPENAI_API_KEY", ""))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verify_after_fix", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)

    rows = read_jsonl(args.input_jsonl)
    rows = rows[: args.limit]

    done = {}
    if args.resume and os.path.exists(args.output_jsonl):
        for r in read_jsonl(args.output_jsonl):
            key = str(r.get("sample_id", r.get("id", r.get("idx", len(done)))))
            done[key] = r

    tokenizer = AutoTokenizer.from_pretrained(args.student_model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.student_model,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    client = OpenAI(api_key=args.api_key.strip(), base_url=args.base_url.strip(), timeout=120.0)

    out_rows = []
    report_rows = []

    if args.resume and os.path.exists(args.output_jsonl):
        out_rows = read_jsonl(args.output_jsonl)
    if args.resume and os.path.exists(args.report_json):
        report_rows = read_jsonl(args.report_json)

    pbar = tqdm(
        enumerate(rows),
        total=len(rows),
        desc="v8 student-signal minfix",
        dynamic_ncols=True,
        mininterval=1.0,
    )

    for idx, row in pbar:
        key = str(row.get("sample_id", row.get("id", row.get("idx", idx))))
        if key in done:
            pbar.set_postfix_str(f"skip idx={idx}")
            continue

        question = (row.get("question") or row.get("problem") or "").strip()
        answer = (row.get("answer") or "").strip()

        steps = split_cot_steps(answer)
        boxed = extract_last_boxed(answer)

        if len(steps) == 0:
            new_row = dict(row)
            new_row["fix_v8_debug"] = {"status": "no_steps"}
            out_rows.append(new_row)
            continue

        step_infos = []
        prefix = []
        for si, step in enumerate(steps):
            sc = score_step(model, tokenizer, question, prefix, step, args.max_model_len)
            risk = compute_risk(sc, si, len(steps), step)
            step_infos.append({"idx": si, "step": step, "score": sc, "risk": risk})
            prefix.append(step)

        selected = sorted(step_infos, key=lambda x: x["risk"], reverse=True)[: args.top_k]
        selected = sorted(selected, key=lambda x: x["idx"])

        prompt = make_teacher_prompt(question, steps, selected, boxed)
        raw_resp = call_gpt4omini(client, args.gpt_model, prompt)
        parsed = parse_json_response(raw_resp)

        revised_answer = (parsed.get("revised_answer") or "").strip()
        if not revised_answer:
            revised_answer = answer

        # 强制保护 boxed，如果 GPT 漏掉最终 boxed，追加原 boxed
        if boxed and boxed not in revised_answer:
            revised_answer = revised_answer.rstrip() + f"\n\nTherefore, the final answer is {boxed}."

        orig_nll = None
        fixed_nll = None
        if args.verify_after_fix:
            orig_nll = score_full_answer_nll(model, tokenizer, question, answer, args.max_model_len)
            fixed_nll = score_full_answer_nll(model, tokenizer, question, revised_answer, args.max_model_len)

        new_row = dict(row)
        new_row["answer"] = revised_answer
        new_row["orig_answer"] = answer
        new_row["fix_v8_debug"] = {
            "status": "ok",
            "selected_steps": selected,
            "edit_summary": parsed.get("edit_summary", []),
            "orig_chars": len(answer),
            "fixed_chars": len(revised_answer),
            "orig_full_nll": orig_nll,
            "fixed_full_nll": fixed_nll,
        }

        rep = {
            "idx": idx,
            "key": key,
            "num_steps": len(steps),
            "selected_step_indices": [x["idx"] for x in selected],
            "selected_risks": [x["risk"] for x in selected],
            "orig_chars": len(answer),
            "fixed_chars": len(revised_answer),
            "orig_full_nll": orig_nll,
            "fixed_full_nll": fixed_nll,
            "edit_summary": parsed.get("edit_summary", []),
        }

        out_rows.append(new_row)
        report_rows.append(rep)

        if (idx + 1) % 5 == 0:
            write_jsonl(args.output_jsonl, out_rows)
            write_jsonl(args.report_json, report_rows)

        msg = (
            f"idx={idx+1}/{len(rows)} key={key} "
            f"steps={len(steps)} selected={[x['idx'] for x in selected]} "
            f"chars {len(answer)}->{len(revised_answer)} "
            f"nll {orig_nll}->{fixed_nll}"
        )
        pbar.set_postfix_str(msg[:180])
        print("[DONE]", msg, flush=True)

    write_jsonl(args.output_jsonl, out_rows)
    write_jsonl(args.report_json, report_rows)

    print("=" * 100)
    print("DONE")
    print("output_jsonl =", args.output_jsonl)
    print("report_json  =", args.report_json)
    print("num_output   =", len(out_rows))
    print("=" * 100)


if __name__ == "__main__":
    main()