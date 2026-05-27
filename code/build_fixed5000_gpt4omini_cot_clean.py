#gap_repro/build_fixed5000_gpt4omini_cot_clean.py
import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from tqdm import tqdm

# 让脚本稳一点：显式加入 /data1/xzh，避免 llm_api 导入失败
sys.path.append("/data1/xzh")

from datasets import load_dataset
from llm_api import call_llm

SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."

QUESTION_BAD_PATTERNS = [
    "translate the above text into english",
    "translate the text above into english",
    "translate the following into english",
    "output the translation result directly",
    "retain the original text",
    "retain the original text's line breaks",
    "keep the original text's line breaks",
    "preserving the original format",
    "preserving the original text's line breaks",
    "the above text has been translated into english",
    "the translation is provided as requested",
    "translated into english",
    "untranslated text remains the same as requested",
    "保留源文本的换行和格式",
    "直接输出翻译结果",
    "翻译成英文",
    "翻译为英文",
    "将上面的文本翻译成英文",
    "请保留源文本的换行和格式",
    "输出翻译结果",
]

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

MATHISH_SOURCE_ALLOWLIST = {
    "olympiads",
    "cn_contest",
    "aops_forum",
    "amc_aime",
    "inequalities",
    "number_theory",
    "olympiads_ref",
}


def contains_any(text: str, pats: List[str]) -> bool:
    t = (text or "").lower()
    return any(p in t for p in pats)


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


def extract_question_from_row(row: Dict) -> str:
    """
    兼容两种来源：
    1) HF: row["prompt"] = [{"role": "...", "content": "..."}]
    2) local jsonl: row["question"]
    """
    if "question" in row and str(row.get("question", "")).strip():
        return normalize_text(str(row["question"]))

    prompt = row.get("prompt")
    if isinstance(prompt, list):
        # 优先找最后一个 user
        for msg in reversed(prompt):
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role", "")).strip().lower()
            content = normalize_text(str(msg.get("content", "")))
            if role == "user" and content:
                return content

        # 再兜底取最后一个非空 content
        for msg in reversed(prompt):
            if isinstance(msg, dict):
                content = normalize_text(str(msg.get("content", "")))
                if content:
                    return content

    return ""


def extract_answer_from_row(row: Dict) -> str:
    """
    兼容两种来源：
    1) HF: row["target"] = [{"role": "assistant", "content": "..."}]
    2) local jsonl: row["answer"]
    """
    if "answer" in row and str(row.get("answer", "")).strip():
        return normalize_text(str(row["answer"]))

    target = row.get("target")
    if isinstance(target, list):
        for msg in target:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role", "")).strip().lower()
            content = normalize_text(str(msg.get("content", "")))
            if role == "assistant" and content:
                return content

        for msg in target:
            if isinstance(msg, dict):
                content = normalize_text(str(msg.get("content", "")))
                if content:
                    return content

    return ""


def is_clean_math_question(question: str) -> Tuple[bool, str]:
    q = normalize_text(question)
    if not q:
        return False, "empty_question"

    if contains_any(q, QUESTION_BAD_PATTERNS):
        return False, "question_wrapper"

    # 额外过滤明显“翻译/改写/输出格式”类样本
    soft_bad = [
        "rewrite",
        "rephrase",
        "paraphrase",
        "润色",
        "改写",
    ]
    if contains_any(q, soft_bad):
        return False, "question_rewrite_like"

    return True, "ok"


def build_generation_prompt(question: str) -> str:
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"Question: {question}\n\n"
        "Please provide a complete step-by-step mathematical solution. "
        "Do not translate or restate the question. "
        "Focus on solving the math problem, and put the final answer within \\boxed{}."
    )


def answer_looks_valid(answer: str) -> Tuple[bool, str]:
    a = normalize_text(answer)
    if not a:
        return False, "empty_answer"

    if contains_any(a, ANSWER_BAD_PATTERNS):
        return False, "answer_bad_pattern"

    if len(a) < 40:
        return False, "too_short"

    if "\\boxed" not in a and "\\fbox" not in a:
        return False, "no_boxed"

    # 很弱的 step-like 判据，避免收明显怪回答
    step_like = [
        "step 1",
        "therefore",
        "thus",
        "hence",
        "we have",
        "=",
        "\\frac",
        "\\sqrt",
    ]
    if not any(x in a.lower() for x in step_like) and not any(x in a for x in ["=", "\\frac", "\\sqrt"]):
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


def load_source_rows(args) -> List[Dict]:
    if args.input_jsonl:
        return load_jsonl(args.input_jsonl)

    ds = load_dataset(args.dataset_name, split=args.split)
    return [dict(x) for x in ds]


def build_candidate_pool(rows: List[Dict], allowlist_only: bool) -> Tuple[List[Dict], Dict]:
    pool = []
    stats = {
        "total_rows": 0,
        "kept_rows": 0,
        "drop_empty_question": 0,
        "drop_question_wrapper": 0,
        "drop_question_rewrite_like": 0,
        "drop_source_not_allowlisted": 0,
    }

    for idx, row in enumerate(rows):
        stats["total_rows"] += 1

        q = extract_question_from_row(row)
        ok, reason = is_clean_math_question(q)
        if not ok:
            key = f"drop_{reason}"
            stats[key] = stats.get(key, 0) + 1
            continue

        data_source = str(row.get("data_source", "") or "").strip()
        if allowlist_only and data_source and data_source not in MATHISH_SOURCE_ALLOWLIST:
            stats["drop_source_not_allowlisted"] += 1
            continue

        item = {
            "sample_id": "",  # 稍后写
            "orig_idx": idx,
            "question": q,
            "data_source": data_source,
            "ability": row.get("ability", ""),
            "extra_info": row.get("extra_info", {}),
        }
        pool.append(item)
        stats["kept_rows"] += 1

    return pool, stats


def sample_fixed_questions(pool: List[Dict], sample_size: int, seed: int) -> List[Dict]:
    if sample_size > len(pool):
        raise ValueError(f"sample_size={sample_size} > clean_pool_size={len(pool)}")

    rng = random.Random(seed)
    indices = list(range(len(pool)))
    rng.shuffle(indices)
    picked = indices[:sample_size]

    out = []
    for i, idx in enumerate(picked):
        item = dict(pool[idx])
        item["sample_id"] = f"fixed5000_{i:05d}_orig_{item['orig_idx']}"
        out.append(item)
    return out


def call_llm_with_retry(prompt: str, model: str, temperature: float, top_p: float, max_tokens: int, retries: int = 4) -> str:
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
        time.sleep(min(8.0, 1.5 * (k + 1)))
    if last_err is not None:
        raise last_err
    return ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_jsonl", type=str, default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_train.jsonl")
    parser.add_argument("--dataset_name", type=str, default="Elliott/Openr1-Math-46k-8192")
    parser.add_argument("--split", type=str, default="train")

    parser.add_argument("--sample_size", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allowlist_only", action="store_true")

    parser.add_argument("--sampled_questions_jsonl", type=str,
                        default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_questions_clean.jsonl")
    parser.add_argument("--output_jsonl", type=str,
                        default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_cleanregen.jsonl")
    parser.add_argument("--bad_output_jsonl", type=str,
                        default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_cleanregen_bad.jsonl")
    parser.add_argument("--report_json", type=str,
                        default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_cleanregen_report.json")

    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_tokens", type=int, default=1500)
    parser.add_argument("--sleep_between_requests", type=float, default=0.5)
    parser.add_argument("--overwrite_sample_file", action="store_true")

    args = parser.parse_args()

    Path(args.sampled_questions_jsonl).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_jsonl).parent.mkdir(parents=True, exist_ok=True)
    Path(args.bad_output_jsonl).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report_json).parent.mkdir(parents=True, exist_ok=True)

    pool_stats = {}
    if os.path.exists(args.sampled_questions_jsonl) and not args.overwrite_sample_file:
        sampled = load_jsonl(args.sampled_questions_jsonl)
        print(f"Loaded existing sampled questions: {args.sampled_questions_jsonl}, n={len(sampled)}")
    else:
        source_rows = load_source_rows(args)
        clean_pool, pool_stats = build_candidate_pool(source_rows, allowlist_only=args.allowlist_only)
        sampled = sample_fixed_questions(clean_pool, args.sample_size, args.seed)

        with open(args.sampled_questions_jsonl, "w", encoding="utf-8") as f:
            for item in sampled:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

        print(f"Saved sampled clean questions to: {args.sampled_questions_jsonl}, n={len(sampled)}")
        print("pool_stats =", json.dumps(pool_stats, ensure_ascii=False, indent=2))

    done_ids = read_done_ids(args.output_jsonl)
    bad_done_ids = read_done_ids(args.bad_output_jsonl)
    skipped_bad = 0
    generated_ok = 0
    generated_bad = 0

    for item in tqdm(sampled, desc="Generating clean CoT"):
        sid = item["sample_id"]
        if sid in done_ids or sid in bad_done_ids:
            continue

        question = item["question"]
        prompt = build_generation_prompt(question)

        try:
            generated = call_llm_with_retry(
                prompt=prompt,
                model=args.model,
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=args.max_tokens,
                retries=4,
            )
        except Exception as e:
            bad_record = dict(item)
            bad_record["error"] = str(e)
            bad_record["_bad_reason"] = "api_error"
            save_jsonl_append(args.bad_output_jsonl, bad_record)
            generated_bad += 1
            continue

        ok, reason = answer_looks_valid(generated)
        if not ok:
            bad_record = dict(item)
            bad_record["answer"] = generated
            bad_record["_bad_reason"] = reason
            save_jsonl_append(args.bad_output_jsonl, bad_record)
            generated_bad += 1
        else:
            record = make_train_record(question, generated, item)
            save_jsonl_append(args.output_jsonl, record)
            generated_ok += 1

        if args.sleep_between_requests > 0:
            time.sleep(args.sleep_between_requests)

    report = {
        "sampled_questions_jsonl": args.sampled_questions_jsonl,
        "output_jsonl": args.output_jsonl,
        "bad_output_jsonl": args.bad_output_jsonl,
        "sample_size": args.sample_size,
        "seed": args.seed,
        "model": args.model,
        "generated_ok": generated_ok,
        "generated_bad": generated_bad,
        "pool_stats": pool_stats,
    }

    with open(args.report_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("Done.")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()