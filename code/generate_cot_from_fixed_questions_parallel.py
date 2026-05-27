#gap_repro/generate_cot_from_fixed_questions_parallel.py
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


def build_prompt(question: str) -> str:
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"Question: {question}\n\n"
        "Please provide a complete step-by-step solution, and put the final answer within \\boxed{}."
    )


def make_train_record(question: str, cot: str, meta: Dict) -> Dict:
    text = (
        "<|im_start|>system\n"
        f"{SYSTEM_PROMPT}<|im_end|>\n"
        "<|im_start|>user\n"
        f"Question: {question}<|im_end|>\n"
        "<|im_start|>assistant\n"
        f"Answer: {cot}"
    )

    return {
        "sample_id": meta["sample_id"],
        "orig_idx": meta.get("orig_idx", -1),
        "text": text,
        "question": question,
        "answer": cot,
        "data_source": meta.get("data_source", ""),
        "ability": meta.get("ability", ""),
        "extra_info": meta.get("extra_info", {}),
    }


def worker(item: Dict, model: str, temperature: float, top_p: float, max_tokens: int) -> Optional[Dict]:
    question = item["question"]
    prompt = build_prompt(question)

    cot = call_llm(
        prompt=prompt,
        model=model,
        temp=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        clean_md=False,
    )

    if not cot:
        return None

    return make_train_record(question, cot, item)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--questions_jsonl",
        type=str,
        default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_questions.jsonl",
    )
    parser.add_argument(
        "--output_jsonl",
        type=str,
        default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot.jsonl",
    )
    parser.add_argument("--model", type=str, default=MODEL_NAME)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_tokens", type=int, default=1500)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--flush_every", type=int, default=20)
    args = parser.parse_args()

    Path(args.output_jsonl).parent.mkdir(parents=True, exist_ok=True)

    questions = load_jsonl(args.questions_jsonl)
    done_ids = read_done_ids(args.output_jsonl)

    pending = [x for x in questions if x["sample_id"] not in done_ids]

    print(f"Loaded questions: {len(questions)}")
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
        futures = {
            executor.submit(
                worker,
                item,
                args.model,
                args.temperature,
                args.top_p,
                args.max_tokens,
            ): item
            for item in pending
        }

        pbar = tqdm(total=len(pending), desc="Generating CoT")

        for future in as_completed(futures):
            item = futures[future]
            sample_id = item["sample_id"]

            try:
                result = future.result()
                if result is not None:
                    with lock:
                        buffer.append(result)
                        done_ids.add(sample_id)
                        if len(buffer) >= args.flush_every:
                            flush_buffer()
                else:
                    print(f"[WARN] Empty response for {sample_id}")
            except Exception as e:
                print(f"[ERROR] sample_id={sample_id} failed: {e}")

            pbar.update(1)

        pbar.close()

    with lock:
        flush_buffer()

    print(f"Done. Saved to: {args.output_jsonl}")


if __name__ == "__main__":
    main()