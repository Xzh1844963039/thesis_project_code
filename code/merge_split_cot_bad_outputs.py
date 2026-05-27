#gap_repro/merge_split_cot_bad_outputs.py
import argparse
import json
from pathlib import Path


def load_jsonl(path: Path):
    rows = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_dir",
        type=str,
        default="/data1/xzh/gap_repro/data/fixed5000_split5",
    )
    parser.add_argument(
        "--output_jsonl",
        type=str,
        default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4o_cot_cleanv5_merged_bad.jsonl",
    )
    parser.add_argument("--num_parts", type=int, default=5)
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    merged = {}

    for i in range(args.num_parts):
        path = input_dir / f"bad_part{i}.jsonl"
        rows = load_jsonl(path)
        print(f"load part{i}: {len(rows)} from {path}")
        for row in rows:
            sid = str(row.get("sample_id", "")).strip()
            if sid:
                merged[sid] = row

    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for sid in sorted(merged.keys()):
            f.write(json.dumps(merged[sid], ensure_ascii=False) + "\n")

    print(f"merged_unique={len(merged)}")
    print(f"saved_to={out_path}")


if __name__ == "__main__":
    main()