#gap_repro/clean_srft_train_data_v1.py
import json
import re
from pathlib import Path

SRC = Path("/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_final.jsonl")
DST = Path("/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_final_cleanv1.jsonl")
BAD = Path("/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_final_cleanv1_dropped.jsonl")

translate_patterns = [
    "translate the above text into english",
    "translate the following into english",
    "output the translation result directly",
    "retain the original text's line breaks",
    "retain the original text",
    "翻译成英文",
    "翻译为英文",
]

rewrite_patterns = [
    "rewrite",
    "paraphrase",
    "rephrase",
    "润色",
    "改写",
]

def contains_any(text: str, patterns):
    t = (text or "").lower()
    return any(p in t for p in patterns)

def is_translation_like(question: str) -> bool:
    return contains_any(question, translate_patterns)

def is_rewrite_like(question: str) -> bool:
    return contains_any(question, rewrite_patterns)

def answer_looks_like_solver(answer: str) -> bool:
    a = (answer or "").lower()
    solver_cues = [
        "to solve",
        "we will solve",
        "we need to solve",
        "step 1",
        "therefore",
        "thus,",
        "hence,",
        "divisibility",
        "equation",
        "inequality",
    ]
    return any(c in a for c in solver_cues)

def has_boxed(answer: str) -> bool:
    a = answer or ""
    return "\\boxed" in a or "\\fbox" in a

def seems_empty_or_bad(answer: str) -> bool:
    a = (answer or "").strip()
    if not a:
        return True
    if len(a) < 20:
        return True
    return False

keep = 0
drop = 0
stats = {
    "translation_mismatch": 0,
    "rewrite_like": 0,
    "no_boxed": 0,
    "empty_or_too_short": 0,
}

with SRC.open("r", encoding="utf-8") as fin, \
     DST.open("w", encoding="utf-8") as fkeep, \
     BAD.open("w", encoding="utf-8") as fdrop:

    for line in fin:
        obj = json.loads(line)
        q = obj.get("question", "")
        a = obj.get("answer", "")

        reason = None

        if is_translation_like(q) and answer_looks_like_solver(a):
            reason = "translation_mismatch"
        elif is_rewrite_like(q):
            reason = "rewrite_like"
        elif seems_empty_or_bad(a):
            reason = "empty_or_too_short"
        elif not has_boxed(a):
            reason = "no_boxed"

        if reason is None:
            fkeep.write(json.dumps(obj, ensure_ascii=False) + "\n")
            keep += 1
        else:
            obj["_drop_reason"] = reason
            fdrop.write(json.dumps(obj, ensure_ascii=False) + "\n")
            drop += 1
            stats[reason] += 1

print("source =", SRC)
print("clean =", DST)
print("dropped =", BAD)
print("keep =", keep)
print("drop =", drop)
print("stats =", stats)