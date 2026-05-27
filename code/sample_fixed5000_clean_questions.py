#gap_repro/sample_fixed5000_clean_questions.py（最新抽取5000条数据并且筛选出题目的代码）
import argparse
import json
import random
import re
from pathlib import Path
from typing import Dict, List

QUESTION_BAD_PATTERNS = [
    # 旧规则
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

    # v4
    "untranslated part",
    "untranslated portion",
    "untranslated text",
    "translated text",
    "translation maintains",
    "the translation maintains",
    "the translation preserves",
    "translation preserves",
    "the translation keeps",
    "translation keeps",
    "sure, here is the translation",
    "here is the translation",
    "please clarify if needed",
    "note:",
    "note that",
    "translated into english while preserving",
    "translated into english while maintaining",
    "the result is as above",
    "翻译结果如上",
    "保留了原文",
    "保留原文",
    "译文如下",
    "如下所示",

    # v5 新增
    "translating the text as requested",
    "translation of the text into english",
    "translation of the text",
    "the answer is as follows",
    "however,",
    "however if you want",
    "however, if you want",
    "however, to keep",
    "as above",
    "the translation retains",
    "the translation preserves the original",
    "while maintaining the original formatting",
    "while preserving the original formatting",
]

SOURCE_ALLOWLIST = {
    "olympiads",
    "cn_contest",
    "aops_forum",
    "amc_aime",
    "inequalities",
    "number_theory",
    "olympiads_ref",
}

SOLUTION_LEAK_PATTERNS = [
    r"rewrite the equation as",
    r"we will choose the number",
    r"the discriminant",
    r"solve these systems and we get the answer",
    r"thus,? we get",
    r"therefore,? we get",
    r"now we have the opportunity to factor",
    r"x_{1,2}",
]

def load_jsonl(path: str) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def normalize_text(s: str) -> str:
    s = (s or "").replace("\r", "\n").strip()
    s = re.sub(r"\n{3,}", "\n\n", s)
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()

def contains_any(text: str, pats: List[str]) -> bool:
    t = (text or "").lower()
    return any(p in t for p in pats)

def looks_like_solution_leak(question: str) -> bool:
    q = question or ""
    low = q.lower()

    if any(re.search(p, low, flags=re.I) for p in SOLUTION_LEAK_PATTERNS):
        return True

    # 很强的启发式：题面里如果已经出现大段“解题过程式”语言，也剔掉
    score = 0
    cues = [
        "we have",
        "thus",
        "therefore",
        "hence",
        "solve these",
        "discriminant",
        "factor the left side",
        "case 1",
        "case 2",
    ]
    for c in cues:
        if c in low:
            score += 1

    if score >= 3:
        return True

    return False

def is_clean_question(question: str) -> bool:
    q = normalize_text(question)
    if not q:
        return False
    if contains_any(q, QUESTION_BAD_PATTERNS):
        return False
    if looks_like_solution_leak(q):
        return False
    return True

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_jsonl", type=str, default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_train.jsonl")
    parser.add_argument("--output_jsonl", type=str, default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_questions_cleanv5.jsonl")
    parser.add_argument("--dropped_jsonl", type=str, default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_questions_cleanv5_dropped.jsonl")
    parser.add_argument("--sample_size", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allowlist_only", action="store_true")
    args = parser.parse_args()

    data = load_jsonl(args.input_jsonl)

    clean_pool = []
    dropped = []

    for idx, item in enumerate(data):
        q = normalize_text(item.get("question", ""))
        ds = str(item.get("data_source", "") or "").strip()

        reason = None
        if not q:
            reason = "empty_question"
        elif not is_clean_question(q):
            reason = "question_wrapper_or_solution_leak"
        elif args.allowlist_only and ds and ds not in SOURCE_ALLOWLIST:
            reason = "source_not_allowlisted"

        if reason is not None:
            dropped.append({
                "orig_idx": idx,
                "question": q,
                "data_source": ds,
                "ability": item.get("ability", ""),
                "extra_info": item.get("extra_info", {}),
                "_drop_reason": reason,
            })
            continue

        clean_pool.append({
            "orig_idx": idx,
            "question": q,
            "data_source": ds,
            "ability": item.get("ability", ""),
            "extra_info": item.get("extra_info", {}),
        })

    if args.sample_size > len(clean_pool):
        raise ValueError(f"sample_size={args.sample_size} > clean_pool_size={len(clean_pool)}")

    rng = random.Random(args.seed)
    indices = list(range(len(clean_pool)))
    rng.shuffle(indices)
    picked = indices[:args.sample_size]

    sampled = []
    for i, pool_idx in enumerate(picked):
        item = dict(clean_pool[pool_idx])
        item["sample_id"] = f"fixed5000_{i:05d}_orig_{item['orig_idx']}"
        sampled.append(item)

    Path(args.output_jsonl).parent.mkdir(parents=True, exist_ok=True)

    with open(args.output_jsonl, "w", encoding="utf-8") as f:
        for item in sampled:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    with open(args.dropped_jsonl, "w", encoding="utf-8") as f:
        for item in dropped:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"input_total={len(data)}")
    print(f"clean_pool={len(clean_pool)}")
    print(f"sampled={len(sampled)}")
    print(f"dropped={len(dropped)}")
    print(f"saved_sampled_to={args.output_jsonl}")
    print(f"saved_dropped_to={args.dropped_jsonl}")

if __name__ == "__main__":
    main()