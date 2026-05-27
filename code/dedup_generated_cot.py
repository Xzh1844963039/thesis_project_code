#gap_repro/dedup_generated_cot.py
import json
from pathlib import Path

INPUT_PATH = "/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot.jsonl"
OUTPUT_PATH = "/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_dedup.jsonl"

records = {}
total = 0
bad = 0

with open(INPUT_PATH, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        total += 1
        try:
            obj = json.loads(line)
        except Exception:
            bad += 1
            continue

        sample_id = obj.get("sample_id", "").strip()
        text = obj.get("text", "").strip()
        answer = obj.get("answer", "").strip()

        if not sample_id or not text or not answer:
            bad += 1
            continue

        # 保留最后一条有效记录
        records[sample_id] = obj

Path(OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    for _, obj in sorted(records.items(), key=lambda x: x[0]):
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")

print(f"total_lines={total}")
print(f"bad_or_empty={bad}")
print(f"unique_valid_sample_ids={len(records)}")
print(f"saved_to={OUTPUT_PATH}")