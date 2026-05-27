#gap_repro/dedup_fixcot_solverfix_v5.py
import argparse
import json
import os
import re
from collections import Counter
from typing import Dict, List, Tuple, Any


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


def write_jsonl(path: str, rows: List[Dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def extract_answer_text(row: Dict) -> str:
    ans = str(row.get("answer", "") or "").strip()
    if ans:
        return ans

    txt = str(row.get("text", "") or "")
    marker = "<|im_start|>assistant"
    if marker in txt:
        pos = txt.find(marker)
        tail = txt[pos + len(marker):].strip()
        if tail.startswith("Answer:"):
            tail = tail[len("Answer:"):].strip()
        return tail
    return ""


def count_words(text: str) -> int:
    return len(re.findall(r"\S+", text or ""))


def row_rank(row: Dict) -> Tuple:
    dbg = row.get("fix_debug", {}) if isinstance(row.get("fix_debug", {}), dict) else {}

    fallback = bool(dbg.get("fallback", False))
    reason = str(dbg.get("reason", "") or "")
    candidate_type = str(dbg.get("candidate_type", "") or "")
    action = str(dbg.get("action", "") or "")

    best_score = dbg.get("best_score", None)
    try:
        best_score = float(best_score) if best_score is not None else -1e9
    except Exception:
        best_score = -1e9

    ans = extract_answer_text(row)
    n_words = count_words(ans)

    # 排序越大越好
    return (
        0 if fallback else 1,                   # 非 fallback 更好
        1 if reason == "ok" else 0,             # ok 更好
        0 if candidate_type == "keep" else 1,   # 真改过更好
        0 if action == "keep" else 1,           # 真改过更好
        best_score,                             # score 高更好
        n_words,                                # 文字更完整更好
    )


def dedup_rows(rows: List[Dict]) -> Tuple[List[Dict], Dict[str, Any]]:
    by_sid: Dict[str, List[Dict]] = {}
    for row in rows:
        sid = str(row.get("sample_id", "")).strip()
        if not sid:
            continue
        by_sid.setdefault(sid, []).append(row)

    deduped = []
    dup_stat = Counter()

    for sid, group in by_sid.items():
        if len(group) == 1:
            deduped.append(group[0])
            continue

        dup_stat[len(group)] += 1
        best = max(group, key=row_rank)
        deduped.append(best)

    deduped.sort(key=lambda x: (
        int(x.get("orig_idx", -1)) if str(x.get("orig_idx", "")).strip() not in {"", "None"} else 10**18,
        str(x.get("sample_id", "")),
    ))

    report = {
        "input_total": len(rows),
        "output_total": len(deduped),
        "removed_total": len(rows) - len(deduped),
        "duplicate_group_stats": dict(sorted(dup_stat.items())),
    }
    return deduped, report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_jsonl", type=str, required=True)
    parser.add_argument("--output_jsonl", type=str, required=True)
    parser.add_argument("--report_json", type=str, required=True)
    args = parser.parse_args()

    rows = load_jsonl(args.input_jsonl)
    deduped, report = dedup_rows(rows)

    os.makedirs(os.path.dirname(args.output_jsonl) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.report_json) or ".", exist_ok=True)

    write_jsonl(args.output_jsonl, deduped)
    with open(args.report_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Saved deduped jsonl to: {args.output_jsonl}")
    print(f"Saved report json to:   {args.report_json}")


if __name__ == "__main__":
    main()