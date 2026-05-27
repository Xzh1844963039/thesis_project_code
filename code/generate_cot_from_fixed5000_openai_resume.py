#gap_repro/generate_cot_from_fixed5000_openai_resume.py（最新代码）
import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Set

from tqdm import tqdm

# 确保能导入 /data1/xzh/llm_api.py
sys.path.append("/data1/xzh")
from llm_api import call_llm  # noqa: E402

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


def read_done_ids(path: str) -> Set[str]:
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


def append_jsonl(path: str, item: Dict):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def save_progress(path: str, obj: Dict):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_progress(path: str) -> Dict:
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def normalize_text(s: str) -> str:
    return (s or "").replace("\r", "\n").strip()


def build_prompt(question: str) -> str:
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"Question: {question}\n\n"
        "Please provide a complete step-by-step mathematical solution. "
        "Solve the problem directly and put the final answer within \\boxed{}."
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
    parser.add_argument(
        "--questions_jsonl",
        type=str,
        default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_questions_cleanv5.jsonl",
    )
    parser.add_argument(
        "--output_jsonl",
        type=str,
        default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4o_cot_cleanv5.jsonl",
    )
    parser.add_argument(
        "--bad_output_jsonl",
        type=str,
        default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4o_cot_cleanv5_bad.jsonl",
    )
    parser.add_argument(
        "--progress_json",
        type=str,
        default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4o_cot_cleanv5_progress.json",
    )
    parser.add_argument("--model", type=str, default="gpt-4o")
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_tokens", type=int, default=1500)
    parser.add_argument("--sleep_between_requests", type=float, default=0.5)
    args = parser.parse_args()

    questions = load_jsonl(args.questions_jsonl)
    done_ids = read_done_ids(args.output_jsonl)
    bad_ids = read_done_ids(args.bad_output_jsonl)
    progress = load_progress(args.progress_json)

    all_finished_ids = set(done_ids) | set(bad_ids)

    print(f"questions_jsonl={args.questions_jsonl}")
    print(f"output_jsonl={args.output_jsonl}")
    print(f"bad_output_jsonl={args.bad_output_jsonl}")
    print(f"progress_json={args.progress_json}")
    print(f"loaded_questions={len(questions)}")
    print(f"already_done={len(done_ids)}")
    print(f"already_bad={len(bad_ids)}")
    print(f"already_finished_total={len(all_finished_ids)}")
    print(f"model={args.model}")

    remaining = [x for x in questions if x["sample_id"] not in all_finished_ids]
    print(f"remaining={len(remaining)}")

    counters = {
        "done": len(done_ids),
        "bad": len(bad_ids),
        "processed_this_run": 0,
    }

    save_progress(
        args.progress_json,
        {
            "questions_jsonl": args.questions_jsonl,
            "output_jsonl": args.output_jsonl,
            "bad_output_jsonl": args.bad_output_jsonl,
            "model": args.model,
            "already_done": len(done_ids),
            "already_bad": len(bad_ids),
            "remaining": len(remaining),
            "last_sample_id": progress.get("last_sample_id", ""),
            "last_status": progress.get("last_status", ""),
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
    )

    pbar = tqdm(remaining, desc="Generating CoT", total=len(remaining))
    for item in pbar:
        sid = item["sample_id"]
        question = normalize_text(item["question"])
        prompt = build_prompt(question)

        status = "bad"
        reason = ""
        generated = ""

        try:
            generated = call_llm(
                prompt=prompt,
                model=args.model,
                temp=args.temperature,
                top_p=args.top_p,
                max_tokens=args.max_tokens,
                clean_md=False,
            )
            generated = normalize_text(generated)

            if generated:
                record = make_train_record(question, generated, item)
                append_jsonl(args.output_jsonl, record)
                status = "done"
                counters["done"] += 1
            else:
                reason = "empty_response"
                bad_item = dict(item)
                bad_item["_bad_reason"] = reason
                append_jsonl(args.bad_output_jsonl, bad_item)
                counters["bad"] += 1

        except Exception as e:
            reason = f"api_error: {str(e)}"
            bad_item = dict(item)
            bad_item["_bad_reason"] = reason
            append_jsonl(args.bad_output_jsonl, bad_item)
            counters["bad"] += 1

        counters["processed_this_run"] += 1

        save_progress(
            args.progress_json,
            {
                "questions_jsonl": args.questions_jsonl,
                "output_jsonl": args.output_jsonl,
                "bad_output_jsonl": args.bad_output_jsonl,
                "model": args.model,
                "already_done": counters["done"],
                "already_bad": counters["bad"],
                "remaining": len(remaining) - counters["processed_this_run"],
                "last_sample_id": sid,
                "last_status": status,
                "last_reason": reason,
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
        )

        if args.sleep_between_requests > 0:
            time.sleep(args.sleep_between_requests)

    print("done")


if __name__ == "__main__":
    main()