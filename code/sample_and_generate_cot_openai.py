#gap_repro/sample_and_generate_cot_openai.py
import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List

from tqdm import tqdm

from llm_api import call_llm

SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."


def load_jsonl(path: str) -> List[Dict]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def save_jsonl_append(path: str, item: Dict):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")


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


def sample_examples(data: List[Dict], sample_size: int, seed: int) -> List[Dict]:
    rng = random.Random(seed)
    if sample_size > len(data):
        raise ValueError(f"sample_size={sample_size} > dataset size={len(data)}")
    indices = list(range(len(data)))
    rng.shuffle(indices)
    picked = indices[:sample_size]

    out = []
    for i, idx in enumerate(picked):
        item = dict(data[idx])
        item["sample_id"] = f"sample_{i:05d}_orig_{idx}"
        out.append(item)
    return out


def build_prompt(question: str) -> str:
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"Question: {question}\n\n"
        f"Please provide a complete step-by-step solution and put the final answer within \\boxed{{}}."
    )


def make_train_record(question: str, generated_answer: str, meta: Dict) -> Dict:
    text = (
        "<|im_start|>system\n"
        f"{SYSTEM_PROMPT}<|im_end|>\n"
        "<|im_start|>user\n"
        f"Question: {question}<|im_end|>\n"
        "<|im_start|>assistant\n"
        f"Answer: {generated_answer}"
    )

    return {
        "sample_id": meta["sample_id"],
        "text": text,
        "question": question,
        "answer": generated_answer,
        "data_source": meta.get("data_source", ""),
        "ability": meta.get("ability", ""),
        "extra_info": meta.get("extra_info", {}),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_jsonl",
        type=str,
        default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_train.jsonl",
    )
    parser.add_argument(
        "--sampled_questions_jsonl",
        type=str,
        default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_sample5000_questions.jsonl",
    )
    parser.add_argument(
        "--output_jsonl",
        type=str,
        default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_sample5000_api_cot.jsonl",
    )
    parser.add_argument("--sample_size", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", type=str, default="")
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_tokens", type=int, default=1500)
    parser.add_argument("--sleep_between_requests", type=float, default=0.5)
    parser.add_argument("--overwrite_sample_file", action="store_true")
    args = parser.parse_args()

    Path(os.path.dirname(args.sampled_questions_jsonl)).mkdir(parents=True, exist_ok=True)
    Path(os.path.dirname(args.output_jsonl)).mkdir(parents=True, exist_ok=True)

    if os.path.exists(args.sampled_questions_jsonl) and not args.overwrite_sample_file:
        sampled = load_jsonl(args.sampled_questions_jsonl)
        print(f"Loaded existing sampled question file: {args.sampled_questions_jsonl}, n={len(sampled)}")
    else:
        data = load_jsonl(args.input_jsonl)
        sampled = sample_examples(data, args.sample_size, args.seed)
        with open(args.sampled_questions_jsonl, "w", encoding="utf-8") as f:
            for item in sampled:
                keep = {
                    "sample_id": item["sample_id"],
                    "question": item["question"],
                    "data_source": item.get("data_source", ""),
                    "ability": item.get("ability", ""),
                    "extra_info": item.get("extra_info", {}),
                }
                f.write(json.dumps(keep, ensure_ascii=False) + "\n")
        print(f"Saved sampled questions to: {args.sampled_questions_jsonl}, n={len(sampled)}")

    done_ids = read_done_ids(args.output_jsonl)
    print(f"Already generated: {len(done_ids)}")

    for item in tqdm(sampled, desc="Generating CoT"):
        sample_id = item["sample_id"]
        if sample_id in done_ids:
            continue

        question = item["question"]
        prompt = build_prompt(question)

        generated = call_llm(
            prompt=prompt,
            model=args.model if args.model else None,
            temp=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            clean_md=False,
        )

        if not generated:
            print(f"[WARN] sample_id={sample_id} got empty response")
            continue

        record = make_train_record(question, generated, item)
        save_jsonl_append(args.output_jsonl, record)
        done_ids.add(sample_id)

        if args.sleep_between_requests > 0:
            time.sleep(args.sleep_between_requests)

    print(f"Done. Output saved to: {args.output_jsonl}")


if __name__ == "__main__":
    main()