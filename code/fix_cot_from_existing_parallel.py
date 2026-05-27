# gap_repro/fix_cot_from_existing_parallel.py
import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional

from tqdm import tqdm

from llm_api import call_llm


SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."
MODEL_NAME = "gpt-4o-mini"


def load_jsonl(path: str) -> List[Dict]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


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
                if "sample_id" in obj:
                    done.add(obj["sample_id"])
            except Exception:
                continue
    return done


def extract_answer_text(item: Dict) -> str:
    ans = str(item.get("answer", "")).strip()
    if ans:
        return ans
    # 兜底：如果 answer 为空，就尝试从 text 里截 assistant 后面的内容
    text = str(item.get("text", "")).strip()
    mark = "<|im_start|>assistant"
    if mark in text:
        pos = text.find(mark)
        tail = text[pos + len(mark):].strip()
        if tail.startswith("Answer:"):
            tail = tail[len("Answer:"):].strip()
        return tail
    return ""


def build_fix_prompt(question: str, original_cot: str) -> str:
    return f"""
You are improving an existing math chain-of-thought.

Goal:
- keep the solution mathematically correct,
- reduce hidden jumps,
- clarify missing intermediate steps when needed,
- preserve key equations, substitutions, and numeric anchors,
- remove redundant fluff,
- keep the reasoning helpful for a smaller student model,
- and make the final answer explicit and consistent.

Rules:
- Do NOT change the problem.
- Do NOT output explanations about what you changed.
- Do NOT mention "rewrite", "improved version", or "here is the fixed solution".
- Keep step-by-step reasoning.
- Prefer explicit equations/substitutions over vague summaries.
- If the original reasoning is already mostly correct, do a light local improvement instead of rewriting everything.
- The last part must still clearly lead to the final boxed answer.

Return only the final improved solution, with no extra commentary.

Problem:
{question}

Original solution:
{original_cot}
""".strip()


def make_train_record(question: str, fixed_cot: str, meta: Dict) -> Dict:
    text = (
        "<|im_start|>system\n"
        f"{SYSTEM_PROMPT}<|im_end|>\n"
        "<|im_start|>user\n"
        f"Question: {question}<|im_end|>\n"
        "<|im_start|>assistant\n"
        f"Answer: {fixed_cot}"
    )

    out = {
        "sample_id": meta["sample_id"],
        "orig_idx": meta.get("orig_idx", -1),
        "text": text,
        "question": question,
        "answer": fixed_cot,
        "data_source": meta.get("data_source", ""),
        "ability": meta.get("ability", ""),
        "extra_info": meta.get("extra_info", {}),
        # 下面这些字段是新增的，方便后面做 baseline vs fix 分析
        "base_answer": extract_answer_text(meta),
        "fix_source": "api_fix_from_existing_cot",
        "fix_model": meta.get("fix_model", MODEL_NAME),
    }
    return out


def worker(
    item: Dict,
    model: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
) -> Optional[Dict]:
    question = str(item.get("question", "")).strip()
    original_cot = extract_answer_text(item)

    if not question:
        raise ValueError("missing question")
    if not original_cot:
        raise ValueError("missing original cot")

    prompt = build_fix_prompt(question, original_cot)

    fixed_cot = call_llm(
        prompt=prompt,
        model=model,
        temp=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        clean_md=False,
    )

    if not fixed_cot:
        return None

    meta = dict(item)
    meta["fix_model"] = model
    return make_train_record(question, fixed_cot, meta)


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
        default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_fixed.jsonl",
    )
    parser.add_argument("--model", type=str, default=MODEL_NAME)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_tokens", type=int, default=1800)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--flush_every", type=int, default=20)
    parser.add_argument("--sleep_between_submits", type=float, default=0.0)
    args = parser.parse_args()

    Path(args.output_jsonl).parent.mkdir(parents=True, exist_ok=True)

    rows = load_jsonl(args.input_jsonl)
    done_ids = read_done_ids(args.output_jsonl)
    pending = [x for x in rows if x.get("sample_id") not in done_ids]

    print(f"Loaded rows: {len(rows)}")
    print(f"Already done: {len(done_ids)}")
    print(f"Pending: {len(pending)}")
    print(f"num_workers={args.num_workers}")

    lock = threading.Lock()
    buffer: List[Dict] = []

    def flush_buffer():
        nonlocal buffer
        if not buffer:
            return
        with open(args.output_jsonl, "a", encoding="utf-8") as f:
            for item in buffer:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        buffer = []

    with ThreadPoolExecutor(max_workers=args.num_workers) as executor:
        futures = {}
        for item in pending:
            future = executor.submit(
                worker,
                item,
                args.model,
                args.temperature,
                args.top_p,
                args.max_tokens,
            )
            futures[future] = item
            if args.sleep_between_submits > 0:
                time.sleep(args.sleep_between_submits)

        pbar = tqdm(total=len(pending), desc="Fixing CoT")

        for future in as_completed(futures):
            item = futures[future]
            sample_id = item.get("sample_id", "")

            try:
                result = future.result()
                if result is not None:
                    with lock:
                        buffer.append(result)
                        done_ids.add(sample_id)
                        if len(buffer) >= args.flush_every:
                            flush_buffer()
                else:
                    print(f"[WARN] Empty fixed response for sample_id={sample_id}")
            except Exception as e:
                print(f"[ERROR] sample_id={sample_id} failed: {e}")

            pbar.update(1)

        pbar.close()

    with lock:
        flush_buffer()

    print(f"Done. Saved to: {args.output_jsonl}")


if __name__ == "__main__":
    main()