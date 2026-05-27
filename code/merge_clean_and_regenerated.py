#gap_repro/merge_clean_and_regenerated.py
import json
from pathlib import Path

CLEAN_PATH = "/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_clean.jsonl"
REGEN_PATH = "/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_regenerated_bad.jsonl"
OUTPUT_PATH = "/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_final.jsonl"


def load_jsonl(path: str):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def main():
    clean_data = load_jsonl(CLEAN_PATH)
    regen_data = load_jsonl(REGEN_PATH)

    merged = {}

    for item in clean_data:
        sid = item.get("sample_id", "")
        if sid:
            merged[sid] = item

    for item in regen_data:
        sid = item.get("sample_id", "")
        if sid:
            merged[sid] = item

    Path(OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for sid in sorted(merged.keys()):
            f.write(json.dumps(merged[sid], ensure_ascii=False) + "\n")

    print(f"clean={len(clean_data)}")
    print(f"regen={len(regen_data)}")
    print(f"merged_unique={len(merged)}")
    print(f"saved_to={OUTPUT_PATH}")


if __name__ == "__main__":
    main()