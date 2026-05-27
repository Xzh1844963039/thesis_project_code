#gap_repro/run_gapaware_fix_existing.py
import os
import sys
import json
import math
from typing import Any, Dict, List, Set, Optional

import yaml
from tqdm import tqdm

THIS_DIR = os.path.abspath(os.path.dirname(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

PROJ_ROOT = os.path.abspath(os.path.join(THIS_DIR, "."))
if PROJ_ROOT not in sys.path:
    sys.path.insert(0, PROJ_ROOT)

from src.teacher_api import TeacherCfg, TeacherLLM
from src.student_scorer import StudentCfg, StudentScorer
from src.gapaware_pipeline import GapAwareCfg, GapAwareRunner
from src.step_metrics import join_steps
from src.data_io import extract_math_answer


SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
        if math.isnan(v) or math.isinf(v):
            return default
        return v
    except Exception:
        return default


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def read_done_ids(out_path: str) -> Set[str]:
    done: Set[str] = set()
    if not os.path.exists(out_path):
        return done
    with open(out_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                sid = str(obj.get("sample_id", ""))
                if sid:
                    done.add(sid)
            except Exception:
                continue
    return done


def extract_existing_cot(item: Dict[str, Any]) -> str:
    ans = str(item.get("answer", "") or "").strip()
    if ans:
        return ans

    txt = str(item.get("text", "") or "")
    marker = "<|im_start|>assistant"
    if marker in txt:
        idx = txt.find(marker)
        tail = txt[idx + len(marker):].strip()
        if tail.startswith("Answer:"):
            tail = tail[len("Answer:"):].strip()
        return tail
    return ""


def extract_gold_answer_from_item(item: Dict[str, Any], cot_text: str) -> str:
    # 优先从 extra_info 里找
    extra = item.get("extra_info", {})
    if isinstance(extra, dict):
        for key in ["gold_answer", "answer", "final_answer", "target_answer"]:
            v = str(extra.get(key, "") or "").strip()
            if v:
                return v

    # 再看顶层可能有没有单独字段
    for key in ["gold_answer", "final_answer", "target_answer"]:
        v = str(item.get(key, "") or "").strip()
        if v:
            return v

    # 最后从现有 CoT 里抽 boxed/final answer
    return extract_math_answer(cot_text)


def make_train_record(question: str, cot: str, meta: Dict[str, Any], fix_debug: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    text = (
        "<|im_start|>system\n"
        f"{SYSTEM_PROMPT}<|im_end|>\n"
        "<|im_start|>user\n"
        f"Question: {question}<|im_end|>\n"
        "<|im_start|>assistant\n"
        f"Answer: {cot}"
    )

    out = {
        "sample_id": meta.get("sample_id", ""),
        "orig_idx": meta.get("orig_idx", -1),
        "text": text,
        "question": question,
        "answer": cot,
        "data_source": meta.get("data_source", ""),
        "ability": meta.get("ability", ""),
        "extra_info": meta.get("extra_info", {}),
    }

    if fix_debug is not None:
        out["fix_debug"] = fix_debug

    return out


class ExistingCotGapAwareRunner(GapAwareRunner):
    """
    不改原 gapaware_pipeline.py 的主体逻辑，
    只把 run_one() 的“第一步 teacher 生成 base COT”替换成现有 existing_cot。
    """

    def run_one_existing(self, q: str, gold_answer: str, existing_cot: str) -> Dict[str, Any]:
        original_generate = self.teacher.generate
        state = {"used": False}

        def wrapped_generate(prompt: str, **kwargs) -> str:
            if not state["used"]:
                state["used"] = True
                return existing_cot
            return original_generate(prompt, **kwargs)

        self.teacher.generate = wrapped_generate
        try:
            return self.run_one(q, gold_answer)
        finally:
            self.teacher.generate = original_generate


def build_fix_summary(res: Dict[str, Any]) -> Dict[str, Any]:
    base_score = res.get("base", {}).get("score", {})
    final_score = res.get("final", {}).get("score", {})
    delta = res.get("delta", {})
    history = res.get("history", [])

    return {
        "base_ppl": _safe_float(base_score.get("ppl", 0.0)),
        "final_ppl": _safe_float(final_score.get("ppl", 0.0)),
        "delta_ppl": _safe_float(delta.get("ppl", 0.0)),
        "base_loss": _safe_float(base_score.get("loss", 0.0)),
        "final_loss": _safe_float(final_score.get("loss", 0.0)),
        "delta_loss": _safe_float(delta.get("loss", 0.0)),
        "base_final_score": _safe_float(base_score.get("final_score", 0.0)),
        "final_final_score": _safe_float(final_score.get("final_score", 0.0)),
        "recover_ok_base": _safe_float(base_score.get("recover_ok", 0.0)),
        "recover_ok_final": _safe_float(final_score.get("recover_ok", 0.0)),
        "n_rounds": len(history),
        "history": history,
    }


def main(cfg_path: str, input_jsonl: str, output_jsonl: str, debug_jsonl: str = ""):
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f)

    student = StudentScorer(StudentCfg(**cfg["student"]))
    teacher = TeacherLLM(TeacherCfg(**cfg["teacher"]))
    runner = ExistingCotGapAwareRunner(GapAwareCfg(**cfg["gapaware"]), student=student, teacher=teacher)

    rows = load_jsonl(input_jsonl)
    os.makedirs(os.path.dirname(output_jsonl) or ".", exist_ok=True)
    done_ids = read_done_ids(output_jsonl)

    fout = open(output_jsonl, "a", encoding="utf-8")
    fdbg = open(debug_jsonl, "a", encoding="utf-8") if debug_jsonl else None

    todo = [r for r in rows if str(r.get("sample_id", "")) not in done_ids]

    print(f"[fix-existing] input = {input_jsonl}")
    print(f"[fix-existing] output = {output_jsonl}")
    print(f"[fix-existing] total = {len(rows)}")
    print(f"[fix-existing] already_done = {len(done_ids)}")
    print(f"[fix-existing] pending = {len(todo)}")
    print(f"[fix-existing] metric = {cfg['gapaware'].get('selection_metric', 'learnability')}")
    print(f"[fix-existing] max_rounds = {cfg['gapaware'].get('max_rounds', 2)}")
    print(f"[fix-existing] topk_gaps = {cfg['gapaware'].get('topk_gaps', 2)}")

    try:
        pbar = tqdm(todo, desc="Fix existing CoT", total=len(todo))
        for item in pbar:
            sample_id = str(item.get("sample_id", ""))
            question = str(item.get("question", "")).strip()
            existing_cot = extract_existing_cot(item).strip()
            gold_answer = extract_gold_answer_from_item(item, existing_cot)

            if not sample_id or not question or not existing_cot or not gold_answer:
                print(f"[skip] sample_id={sample_id} missing field(s)")
                continue

            try:
                res = runner.run_one_existing(question, gold_answer, existing_cot)
            except Exception as e:
                print(f"[error] sample_id={sample_id} failed: {e}")
                continue

            final_steps = res.get("final", {}).get("steps", [])
            if final_steps:
                fixed_cot = join_steps(final_steps)
            else:
                fixed_cot = existing_cot

            debug_info = build_fix_summary(res)
            out_row = make_train_record(question, fixed_cot, item, fix_debug=debug_info)

            fout.write(json.dumps(out_row, ensure_ascii=False) + "\n")
            fout.flush()

            if fdbg is not None:
                dbg = {
                    "sample_id": sample_id,
                    "question": question,
                    "gold_answer": gold_answer,
                    "base_answer": existing_cot,
                    "fixed_answer": fixed_cot,
                    "raw_result": res,
                }
                fdbg.write(json.dumps(dbg, ensure_ascii=False) + "\n")
                fdbg.flush()

            b_ppl = _safe_float(res.get("base", {}).get("score", {}).get("ppl", 0.0))
            f_ppl = _safe_float(res.get("final", {}).get("score", {}).get("ppl", 0.0))
            b_loss = _safe_float(res.get("base", {}).get("score", {}).get("loss", 0.0))
            f_loss = _safe_float(res.get("final", {}).get("score", {}).get("loss", 0.0))
            improved = (math.isfinite(b_ppl) and math.isfinite(f_ppl) and (f_ppl < b_ppl))

            print(
                f"[sample_id={sample_id}] "
                f"base_ppl={b_ppl:.4f} final_ppl={f_ppl:.4f} delta_ppl={f_ppl - b_ppl:+.4f} "
                f"base_loss={b_loss:.4f} final_loss={f_loss:.4f} delta_loss={f_loss - b_loss:+.4f} "
                f"improved={'Y' if improved else 'N'}"
            )

    finally:
        fout.close()
        if fdbg is not None:
            fdbg.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", type=str, default="./configs/gapaware_qwen25_general_1p5b_deepmath_1000_solverv3.yaml")
    parser.add_argument(
        "--input_jsonl",
        type=str,
        default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_final.jsonl",
    )
    parser.add_argument(
        "--output_jsonl",
        type=str,
        default="/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_gapfix.jsonl",
    )
    parser.add_argument(
        "--debug_jsonl",
        type=str,
        default="/data1/xzh/gap_repro/out/srft_openr1_math_46k_fixed5000_gpt4omini_cot_gapfix.debug.jsonl",
    )
    args = parser.parse_args()

    main(
        cfg_path=args.cfg,
        input_jsonl=args.input_jsonl,
        output_jsonl=args.output_jsonl,
        debug_jsonl=args.debug_jsonl,
    )