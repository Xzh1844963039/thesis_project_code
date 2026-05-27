#gap_repro/filter_clean_cot.py
import json
from pathlib import Path

INPUT_PATH = "/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_dedup.jsonl"
BAD_PATH = "/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_bad.jsonl"
OUTPUT_PATH = "/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_clean.jsonl"


def load_bad_ids(path: str) -> set:
    bad_ids = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            sid = obj.get("sample_id", "")
            if sid:
                bad_ids.add(sid)
    return bad_ids


def main():
    bad_ids = load_bad_ids(BAD_PATH)

    total = 0
    kept = 0
    removed = 0

    Path(OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)

    with open(INPUT_PATH, "r", encoding="utf-8") as fin, open(OUTPUT_PATH, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            total += 1
            obj = json.loads(line)
            sid = obj.get("sample_id", "")
            if sid in bad_ids:
                removed += 1
                continue
            fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
            kept += 1

    print(f"total={total}")
    print(f"removed_bad={removed}")
    print(f"kept_clean={kept}")
    print(f"saved_to={OUTPUT_PATH}")


if __name__ == "__main__":
    main()