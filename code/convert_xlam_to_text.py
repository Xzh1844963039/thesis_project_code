#gap_repro/tool_use/convert_xlam_to_text.py
import json
import argparse


def to_text(value):
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_json", type=str, required=True)
    parser.add_argument("--output_jsonl", type=str, required=True)
    parser.add_argument("--max_samples", type=int, default=-1)
    args = parser.parse_args()

    with open(args.input_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    if args.max_samples > 0:
        data = data[:args.max_samples]

    with open(args.output_jsonl, "w", encoding="utf-8") as fout:
        for row in data:
            query = row["query"]
            tools = row["tools"]
            answers = row["answers"]

            text = (
                f"<user>{to_text(query)}</user>\n\n"
                f"<tools>{to_text(tools)}</tools>\n\n"
                f"<calls>{to_text(answers)}</calls>"
            )

            fout.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")

    print(f"done: wrote {len(data)} samples to {args.output_jsonl}")


if __name__ == "__main__":
    main()