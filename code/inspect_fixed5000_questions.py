#gap_repro/inspect_fixed5000_questions.py（最新检查5000条数据的问题筛选的怎么样的代码）
import argparse
import json
from collections import Counter

KEYWORDS = [
    "translate", "translation", "rewrite", "rephrase", "paraphrase",
    "output directly", "retain the original text", "line breaks",
    "翻译", "改写", "润色"
]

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
    parser.add_argument("--input_jsonl", type=str, default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_questions_cleanv3.jsonl")
    parser.add_argument("--show_n", type=int, default=20)
    args = parser.parse_args()

    rows = load_jsonl(args.input_jsonl)

    c_ds = Counter()
    c_ab = Counter()
    suspicious = []

    for i, obj in enumerate(rows):
        q = (obj.get("question", "") or "").lower()
        c_ds[obj.get("data_source", "MISSING")] += 1
        c_ab[obj.get("ability", "MISSING")] += 1

        if any(k in q for k in KEYWORDS):
            suspicious.append((i, obj))

    print("total =", len(rows))

    print("\ndata_source:")
    for k, v in c_ds.most_common():
        print(v, k)

    print("\nability:")
    for k, v in c_ab.most_common():
        print(v, k)

    print(f"\nsuspicious_count = {len(suspicious)}")
    for i, obj in suspicious[:args.show_n]:
        print("=" * 100)
        print("idx =", i)
        print("sample_id =", obj.get("sample_id"))
        print("orig_idx =", obj.get("orig_idx"))
        print("data_source =", obj.get("data_source"))
        print("ability =", obj.get("ability"))
        print("question =", obj.get("question", "")[:1200])

    print("\nfirst_examples:")
    for i, obj in enumerate(rows[:args.show_n]):
        print("=" * 100)
        print("idx =", i)
        print("sample_id =", obj.get("sample_id"))
        print("orig_idx =", obj.get("orig_idx"))
        print("data_source =", obj.get("data_source"))
        print("question =", obj.get("question", "")[:800])

if __name__ == "__main__":
    main()