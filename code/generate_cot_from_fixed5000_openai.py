#gap_repro/generate_cot_from_fixed5000_openai.py（最新代码）
import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List

from tqdm import tqdm
from llm_api import call_llm

SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."

ANSWER_BAD_PATTERNS = [
    "sure! here is the translation",
    "to translate the text into english",
    "the translation is provided as requested",
    "translated into english while preserving",
    "the original text has been translated into english",
    "to translate the text into english while maintaining the format",
    "i'm sorry",
    "i cannot",
    "i can't",
    "openai",
    "help.openai.com",
    "traceback",
    "error code",
    "rate limit",
]

def load_jsonl(path: str) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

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

def build_prompt(question: str) -> str:
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"Question: {question}\n\n"
        "Please provide a complete step-by-step mathematical solution. "
        "Do not translate or restate the question. "
        "Solve the math problem directly, and put the final answer within \\boxed{}."
    )

def answer_looks_valid(answer: str):
    a = normalize_text(answer)
    if not a:
        return False, "empty_answer"
    low = a.lower()

    if any(p in low for p in ANSWER_BAD_PATTERNS):
        return False, "answer_bad_pattern"

    if len(a) < 40:
        return False, "too_short"

    if "\\boxed" not in a and "\\fbox" not in a:
        return False, "no_boxed"

    step_like = ["step 1", "therefore", "thus", "hence", "we have"]
    if not any(x in low for x in step_like) and not any(x in a for x in ["=", "\\frac", "\\sqrt"]):
        return False, "not_step_like"

    return True, "ok"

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
        "orig_idx": meta.get("orig_idx", -1),
        "text": text,
        "question": question,
        "answer": generated_answer,
        "data_source": meta.get("data_source", ""),
        "ability": meta.get("ability", ""),
        "extra_info": meta.get("extra_info", {}),
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions_jsonl", type=str, default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_questions_cleanv3.jsonl")
    parser.add_argument("--output_jsonl", type=str, default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4o_cot_cleanv3.jsonl")
    parser.add_argument("--bad_output_jsonl", type=str, default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4o_cot_cleanv3_bad.jsonl")
    parser.add_argument("--model", type=str, default="gpt-4o")
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_tokens", type=int, default=1500)
    parser.add_argument("--sleep_between_requests", type=float, default=0.5)
    args = parser.parse_args()

    Path(args.output_jsonl).parent.mkdir(parents=True, exist_ok=True)

    questions = load_jsonl(args.questions_jsonl)
    done_ids = read_done_ids(args.output_jsonl)
    bad_done_ids = read_done_ids(args.bad_output_jsonl)

    print(f"loaded_questions={len(questions)}")
    print(f"already_done={len(done_ids)}")
    print(f"already_bad={len(bad_done_ids)}")
    print(f"model={args.model}")

    for item in tqdm(questions, desc="Generating CoT"):
        sid = item["sample_id"]
        if sid in done_ids or sid in bad_done_ids:
            continue

        question = item["question"]
        prompt = build_prompt(question)

        try:
            generated = call_llm(
                prompt=prompt,
                model=args.model,
                temp=args.temperature,
                top_p=args.top_p,
                max_tokens=args.max_tokens,
                clean_md=False,
            )
        except Exception as e:
            bad_item = dict(item)
            bad_item["_bad_reason"] = f"api_error: {str(e)}"
            save_jsonl_append(args.bad_output_jsonl, bad_item)
            continue

        ok, reason = answer_looks_valid(generated)
        if not ok:
            bad_item = dict(item)
            bad_item["answer"] = generated
            bad_item["_bad_reason"] = reason
            save_jsonl_append(args.bad_output_jsonl, bad_item)
        else:
            record = make_train_record(question, generated, item)
            save_jsonl_append(args.output_jsonl, record)

        if args.sleep_between_requests > 0:
            time.sleep(args.sleep_between_requests)

    print("done")

if __name__ == "__main__":
    main()