#gap_repro/check_cot_quality.py
import json
import re
from collections import Counter
from pathlib import Path

INPUT_PATH = "/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_dedup.jsonl"
BAD_PATH = "/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_bad.jsonl"
REPORT_PATH = "/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_check_report.json"

SYSTEM_MARK = "<|im_start|>system"
USER_MARK = "<|im_start|>user"
ASSISTANT_MARK = "<|im_start|>assistant"
ANSWER_PREFIX = "Answer:"

SUSPECT_PATTERNS = [
    r"Traceback",
    r"Error code:\s*\d+",
    r"invalid_request_error",
    r"BadRequestError",
    r"timeout",
    r"rate limit",
    r"I cannot",
    r"I can't",
    r"I'm sorry",
    r"抱歉",
    r"无法",
    r"作为AI",
    r"OpenAI",
    r"help\.openai\.com",
    r"JSON body",
]

STEP_PATTERNS = [
    r"step\s*1",
    r"first[,:\s]",
    r"second[,:\s]",
    r"therefore",
    r"thus",
    r"so,",
    r"we have",
    r"let us",
    r"最后",
    r"首先",
    r"因此",
]

BOX_PATTERNS = [
    r"\\boxed\{.*?\}",
    r"boxed",
]


def is_suspect_text(s: str) -> list:
    hits = []
    for p in SUSPECT_PATTERNS:
        if re.search(p, s, flags=re.I | re.S):
            hits.append(p)
    return hits


def has_step_like_reasoning(s: str) -> bool:
    for p in STEP_PATTERNS:
        if re.search(p, s, flags=re.I | re.S):
            return True
    # 额外启发式：多行且有公式/推导痕迹
    if s.count("\n") >= 2 and (
        "=" in s or "\\frac" in s or "\\sqrt" in s or "$" in s or "∴" in s
    ):
        return True
    return False


def has_final_answer_signal(s: str) -> bool:
    for p in BOX_PATTERNS:
        if re.search(p, s, flags=re.I | re.S):
            return True
    if re.search(r"final answer", s, flags=re.I):
        return True
    return False


def main():
    total = 0
    bad_json = 0
    good = 0
    bad = 0
    sample_ids = []
    reasons_counter = Counter()
    bad_records = []

    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                bad += 1
                reasons_counter["empty_line"] += 1
                bad_records.append({"line_no": line_no, "reason": ["empty_line"], "raw": ""})
                continue

            total += 1
            try:
                obj = json.loads(line)
            except Exception:
                bad_json += 1
                bad += 1
                reasons_counter["bad_json"] += 1
                bad_records.append({"line_no": line_no, "reason": ["bad_json"], "raw": line[:500]})
                continue

            reasons = []

            sample_id = str(obj.get("sample_id", "")).strip()
            text = str(obj.get("text", "")).strip()
            question = str(obj.get("question", "")).strip()
            answer = str(obj.get("answer", "")).strip()

            if not sample_id:
                reasons.append("missing_sample_id")
            else:
                sample_ids.append(sample_id)

            if not question:
                reasons.append("missing_question")

            if not text:
                reasons.append("missing_text")

            if not answer:
                reasons.append("missing_answer")

            if text:
                if SYSTEM_MARK not in text:
                    reasons.append("missing_system_mark")
                if USER_MARK not in text:
                    reasons.append("missing_user_mark")
                if ASSISTANT_MARK not in text:
                    reasons.append("missing_assistant_mark")
                if ANSWER_PREFIX not in text:
                    reasons.append("missing_answer_prefix")

            if answer:
                if len(answer.strip()) < 20:
                    reasons.append("answer_too_short")
                if len(answer) > 12000:
                    reasons.append("answer_too_long")

                suspect_hits = is_suspect_text(answer)
                if suspect_hits:
                    reasons.append("contains_error_or_refusal_pattern")

                if not has_step_like_reasoning(answer):
                    reasons.append("not_step_like")
                if not has_final_answer_signal(answer):
                    reasons.append("no_final_answer_signal")

            if reasons:
                bad += 1
                for r in reasons:
                    reasons_counter[r] += 1
                bad_records.append({
                    "line_no": line_no,
                    "sample_id": sample_id,
                    "reason": reasons,
                    "question_preview": question[:200],
                    "answer_preview": answer[:500],
                })
            else:
                good += 1

    dup_count = sum(c - 1 for c in Counter(sample_ids).values() if c > 1)

    Path(BAD_PATH).parent.mkdir(parents=True, exist_ok=True)

    with open(BAD_PATH, "w", encoding="utf-8") as f:
        for item in bad_records:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    report = {
        "input_path": INPUT_PATH,
        "total_nonempty_lines": total,
        "good_records": good,
        "bad_records": bad,
        "bad_json": bad_json,
        "duplicate_sample_id_extra_count": dup_count,
        "reason_counter": dict(reasons_counter),
        "bad_records_path": BAD_PATH,
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()