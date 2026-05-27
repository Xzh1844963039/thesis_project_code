#gap_repro/sample_fixed_questions.py
import argparse
import json
import random
from pathlib import Path
from typing import Dict, List


def load_jsonl(path: str) -> List[Dict]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_jsonl",
        type=str,
        default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_train.jsonl",
    )
    parser.add_argument(
        "--output_jsonl",
        type=str,
        default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_questions.jsonl",
    )
    parser.add_argument("--sample_size", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data = load_jsonl(args.input_jsonl)
    n = len(data)
    if args.sample_size > n:
        raise ValueError(f"sample_size={args.sample_size} > dataset size={n}")

    rng = random.Random(args.seed)
    indices = list(range(n))
    rng.shuffle(indices)
    picked = indices[:args.sample_size]

    Path(args.output_jsonl).parent.mkdir(parents=True, exist_ok=True)

    with open(args.output_jsonl, "w", encoding="utf-8") as f:
        for i, idx in enumerate(picked):
            item = data[idx]
            out = {
                "sample_id": f"fixed5000_{i:05d}_orig_{idx}",
                "orig_idx": idx,
                "question": item["question"],
                "data_source": item.get("data_source", ""),
                "ability": item.get("ability", ""),
                "extra_info": item.get("extra_info", {}),
            }
            f.write(json.dumps(out, ensure_ascii=False) + "\n")

    print(f"Saved {args.sample_size} fixed sampled questions to: {args.output_jsonl}")


if __name__ == "__main__":
    main()