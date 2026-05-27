#gap_repro/prepare_srft_openr1_sft.py
from datasets import load_dataset
import json
from pathlib import Path

SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."

def extract_question(prompt_field):
    # prompt_field is expected to be a list like:
    # [{"role": "...", "content": "..."}, {"role": "...", "content": "..."}]
    if isinstance(prompt_field, list):
        for msg in reversed(prompt_field):
            if isinstance(msg, dict) and "content" in msg:
                content = str(msg["content"]).strip()
                if content:
                    return content
    return ""

def extract_answer(target_field):
    # target is expected to be a list with one assistant answer
    if isinstance(target_field, list):
        for msg in target_field:
            if isinstance(msg, dict) and "content" in msg:
                content = str(msg["content"]).strip()
                if content:
                    return content
    return ""

def main():
    ds = load_dataset("Elliott/Openr1-Math-46k-8192", split="train")

    out_path = Path("srft_openr1_math_46k_train.jsonl")
    n = 0

    with out_path.open("w", encoding="utf-8") as f:
        for row in ds:
            question = extract_question(row.get("prompt"))
            answer = extract_answer(row.get("target"))

            if not question or not answer:
                continue

            text = (
                "<|im_start|>system\n"
                f"{SYSTEM_PROMPT}<|im_end|>\n"
                "<|im_start|>user\n"
                f"Question: {question}<|im_end|>\n"
                "<|im_start|>assistant\n"
                f"Answer: {answer}"
            )

            item = {
                "text": text,
                "question": question,
                "answer": answer,
                "data_source": row.get("data_source", ""),
                "ability": row.get("ability", ""),
                "extra_info": row.get("extra_info", {}),
            }
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            n += 1

    print(f"saved {n} rows to {out_path.resolve()}")

if __name__ == "__main__":
    main()