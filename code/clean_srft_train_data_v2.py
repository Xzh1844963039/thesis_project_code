#gap_repro/clean_srft_train_data_v2.py
import json
from pathlib import Path

SRC = Path("/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_final.jsonl")
DST = Path("/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_final_cleanv2.jsonl")
BAD = Path("/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_final_cleanv2_dropped.jsonl")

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
]

def contains_any(text: str, pats):
    t = (text or "").lower()
    return any(p in t for p in pats)

def has_boxed(answer: str) -> bool:
    a = answer or ""
    return "\\boxed" in a or "\\fbox" in a

keep = 0
drop = 0
stats = {
    "question_wrapper": 0,
    "answer_wrapper": 0,
    "no_boxed": 0,
}

with SRC.open("r", encoding="utf-8") as fin, \
     DST.open("w", encoding="utf-8") as fkeep, \
     BAD.open("w", encoding="utf-8") as fdrop:

    for line in fin:
        obj = json.loads(line)
        q = obj.get("question", "")
        a = obj.get("answer", "")

        reason = None
        if contains_any(q, QUESTION_BAD_PATTERNS):
            reason = "question_wrapper"
        elif contains_any(a, ANSWER_BAD_PATTERNS):
            reason = "answer_wrapper"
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