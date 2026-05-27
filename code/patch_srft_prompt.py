#gap_repro/patch_srft_prompt.py
from pathlib import Path

target = Path(r"/data1/xzh/gap_repro/One-Shot-RLVR/Qwen2.5-Eval/evaluation/utils.py")

text = target.read_text(encoding="utf-8")

old = '''"qwen25-math-cot": (
        "<|im_start|>system\\nPlease reason step by step, and put your final answer within \\\\boxed{{}}.<|im_end|>\\n"
        "<|im_start|>user\\n{input}<|im_end|>\\n"
        "<|im_start|>assistant\\n",
        "{output}",
        "\\n\\n",
    ),'''

new = '''"qwen25-math-cot": (
        "<|im_start|>system\\nPlease reason step by step, and put your final answer within \\\\boxed{{}}.<|im_end|>\\n"
        "<|im_start|>user\\nQuestion: {input}<|im_end|>\\n"
        "<|im_start|>assistant\\nAnswer:",
        "{output}",
        "\\n\\n",
    ),'''

if old not in text:
    raise SystemExit("Target prompt block not found. Please check utils.py manually.")

text = text.replace(old, new)
target.write_text(text, encoding="utf-8")
print("Patched utils.py with SRFT-style unified prompt template.")