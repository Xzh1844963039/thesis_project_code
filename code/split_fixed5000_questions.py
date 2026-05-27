#gap_repro/split_fixed5000_questions.py（最新代码）
import argparse
import json
from pathlib import Path


def load_jsonl(path: str):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_jsonl",
        type=str,
        default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_questions_cleanv5.jsonl",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/data1/xzh/gap_repro/data/fixed5000_split5",
    )
    parser.add_argument("--num_parts", type=int, default=5)
    args = parser.parse_args()

    rows = load_jsonl(args.input_jsonl)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    parts = [[] for _ in range(args.num_parts)]
    for i, row in enumerate(rows):
        parts[i % args.num_parts].append(row)

    for i, part in enumerate(parts):
        out_path = out_dir / f"questions_part{i}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for row in part:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"part{i}: {len(part)} -> {out_path}")

    print(f"total={len(rows)}")
    print(f"saved_to={out_dir}")


if __name__ == "__main__":
    main()