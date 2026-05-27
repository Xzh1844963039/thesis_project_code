#gap_repro/regenerate_bad_cot.py
import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List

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
            obj = json.loads(line)
            sid = obj.get("sample_id", "")
            if sid:
                done.add(sid)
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--questions_jsonl",
        type=str,
        default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_questions.jsonl",
    )
    parser.add_argument(
        "--bad_jsonl",
        type=str,
        default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_bad.jsonl",
    )
    parser.add_argument(
        "--output_jsonl",
        type=str,
        default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_regenerated_bad.jsonl",
    )
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_tokens", type=int, default=1500)
    parser.add_argument("--sleep_between_requests", type=float, default=0.5)
    args = parser.parse_args()

    questions = load_jsonl(args.questions_jsonl)
    bad_items = load_jsonl(args.bad_jsonl)

    qmap = {x["sample_id"]: x for x in questions}
    target_ids = []
    for x in bad_items:
        sid = x.get("sample_id", "")
        if sid and sid not in target_ids:
            target_ids.append(sid)

    done_ids = read_done_ids(args.output_jsonl)

    Path(args.output_jsonl).parent.mkdir(parents=True, exist_ok=True)

    print(f"total_bad_ids={len(target_ids)}")
    print(f"already_done={len(done_ids)}")

    for sid in tqdm(target_ids, desc="Regenerating bad CoT"):
        if sid in done_ids:
            continue

        item = qmap.get(sid)
        if item is None:
            print(f"[WARN] sample_id={sid} not found in questions file")
            continue

        question = item["question"]
        prompt = build_prompt(question)

        cot = call_llm(
            prompt=prompt,
            model=MODEL_NAME,
            temp=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            clean_md=False,
        )

        if not cot:
            print(f"[WARN] Empty response for {sid}")
            continue

        record = make_train_record(question, cot, item)
        save_jsonl_append(args.output_jsonl, record)
        done_ids.add(sid)

        if args.sleep_between_requests > 0:
            time.sleep(args.sleep_between_requests)

    print(f"Done. Saved to: {args.output_jsonl}")


if __name__ == "__main__":
    main()