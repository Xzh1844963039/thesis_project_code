import os
import sys
import gc
import json
import math
import re
from typing import Any, Dict, List, Set

import yaml
import torch
from tqdm import tqdm

THIS_DIR = os.path.abspath(os.path.dirname(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

PROJ_ROOT = os.path.abspath(os.path.join(THIS_DIR, ".."))
if PROJ_ROOT not in sys.path:
    sys.path.insert(0, PROJ_ROOT)

from src.teacher_api import TeacherCfg, TeacherLLM
from src.student_scorer import StudentCfg, StudentScorer
from src.gapaware_pipeline import GapAwareCfg, GapAwareRunner
from src.data_io import extract_math_answer


SYSTEM_PROMPT = (
    "Please reason step by step, and put your final answer within \\boxed{}."
)


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
        if math.isnan(v) or math.isinf(v):
            return default
        return v
    except Exception:
        return default


def _load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    return rows


def _load_done_ids(path: str) -> Set[int]:
    done: Set[int] = set()
    if not os.path.exists(path):
        return done
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                idx = int(obj.get("orig_idx", obj.get("id", -1)))
                if idx >= 0:
                    done.add(idx)
            except Exception:
                continue
    return done


def _extract_existing_cot(item: Dict[str, Any]) -> str:
    for k in ["cot", "solution", "answer", "response", "completion"]:
        v = str(item.get(k, "") or "").strip()
        if v:
            return v

    extra = item.get("extra_info", {})
    if isinstance(extra, dict):
        for k in ["cot", "solution", "answer", "response", "completion"]:
            v = str(extra.get(k, "") or "").strip()
            if v:
                return v

    text = str(item.get("text", "") or "").strip()
    if text:
        marker = "<|im_start|>assistant"
        pos = text.rfind(marker)
        if pos >= 0:
            tail = text[pos + len(marker):].strip()
            if tail.startswith("Answer:"):
                tail = tail[len("Answer:"):].strip()
            return tail
        return text

    return ""


def _extract_gold_answer(item: Dict[str, Any], cot_text: str) -> str:
    extra = item.get("extra_info", {})
    if isinstance(extra, dict):
        for k in ["gold_answer", "final_answer", "target_answer", "answer"]:
            v = str(extra.get(k, "") or "").strip()
            if v:
                return v

    for k in ["gold_answer", "final_answer", "target_answer"]:
        v = str(item.get(k, "") or "").strip()
        if v:
            return v

    return extract_math_answer(cot_text)


def _make_train_record(question: str, cot: str, meta: Dict[str, Any], debug_info: Dict[str, Any]) -> Dict[str, Any]:
    text = (
        "<|im_start|>system\n"
        f"{SYSTEM_PROMPT}<|im_end|>\n"
        "<|im_start|>user\n"
        f"Question: {question}<|im_end|>\n"
        "<|im_start|>assistant\n"
        f"Answer: {cot}"
    )

    return {
        "sample_id": meta.get("sample_id", ""),
        "orig_idx": meta.get("orig_idx", -1),
        "text": text,
        "question": question,
        "answer": cot,
        "data_source": meta.get("data_source", ""),
        "ability": meta.get("ability", ""),
        "extra_info": meta.get("extra_info", {}),
        "fix_debug": debug_info,
    }


def _count_math_anchors(text: str) -> int:
    t = text or ""
    score = 0
    score += len(re.findall(r"\\[A-Za-z]+", t))
    score += len(re.findall(r"-?\d+(?:\.\d+)?", t))
    score += t.count("=")
    return score


def _num_steps(text: str) -> int:
    if not text:
        return 0
    return len([x for x in text.splitlines() if x.strip()])


def _final_fix_gate(existing_cot: str, fixed_cot: str, debug_info: Dict[str, Any]) -> bool:
    if not fixed_cot.strip():
        return False

    old_n = _num_steps(existing_cot)
    new_n = _num_steps(fixed_cot)

    # 不要无意义膨胀
    if old_n > 0 and new_n > max(old_n + 4, int(old_n * 1.8) + 1):
        return False

    old_anchor = _count_math_anchors(existing_cot)
    new_anchor = _count_math_anchors(fixed_cot)
    if old_anchor > 0 and new_anchor < 0.70 * old_anchor:
        return False

    base_ppl = _safe_float(debug_info.get("base_ppl", 0.0), 1e9)
    final_ppl = _safe_float(debug_info.get("final_ppl", 0.0), 1e9)

    # fix-only 场景下，至少要求不更差
    if math.isfinite(base_ppl) and math.isfinite(final_ppl) and final_ppl > base_ppl:
        return False

    return True


class ExistingCotGapAwareRunner(GapAwareRunner):
    """
    只改初始化来源：
    原来 run_one() 里第一步是 teacher 生成 base COT；
    现在改成直接把 existing_cot 当成第一步输入。
    其它 gap-aware / candidate / rerank / recoverability 逻辑全部照旧。
    """

    def run_one_existing(self, q: str, gold_answer: str, existing_cot: str) -> Dict[str, Any]:
        raw_generate = self.teacher.generate
        state = {"used": False}

        def patched_generate(prompt: str, **kwargs) -> str:
            if not state["used"]:
                state["used"] = True
                return existing_cot
            return raw_generate(prompt, **kwargs)

        self.teacher.generate = patched_generate
        try:
            return self.run_one(q, gold_answer)
        finally:
            self.teacher.generate = raw_generate

    def _teacher_candidates_once(self, q: str, steps: List[str], k_1based: int, feedback: str) -> List[Dict[str, Any]]:
        extra_fix_rules = (
            "\nAdditional fix-only constraints:\n"
            "- Do NOT rewrite the whole solution.\n"
            "- Prefer local and minimal edits only.\n"
            "- Preserve useful equations, substitutions, and numeric anchors.\n"
            "- Keep the edited step locally compatible with both prefix and suffix.\n"
            "- If the current step is already acceptable, keep it close to the original.\n"
            "- Avoid making the reasoning much longer unless a missing bridge is truly necessary.\n"
            "- Keep strategy / pivot / branch-reject / sanity-check edits short and local.\n"
            "- Do not add generic teaching fluff.\n"
        )
        return super()._teacher_candidates_once(q, steps, k_1based, feedback + extra_fix_rules)


def _build_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {
            "n": 0,
            "improved_rate_by_ppl": 0.0,
            "improved_rate_by_loss": 0.0,
            "avg_base_ppl": 0.0,
            "avg_final_ppl": 0.0,
            "avg_base_loss": 0.0,
            "avg_final_loss": 0.0,
        }

    ppl_improved = 0
    loss_improved = 0
    base_ppls, final_ppls = [], []
    base_losses, final_losses = [], []

    for r in rows:
        dbg = r.get("fix_debug", {})
        bp = _safe_float(dbg.get("base_ppl", 0.0))
        fp = _safe_float(dbg.get("final_ppl", 0.0))
        bl = _safe_float(dbg.get("base_loss", 0.0))
        fl = _safe_float(dbg.get("final_loss", 0.0))

        base_ppls.append(bp)
        final_ppls.append(fp)
        base_losses.append(bl)
        final_losses.append(fl)

        if math.isfinite(bp) and math.isfinite(fp) and fp < bp:
            ppl_improved += 1
        if math.isfinite(bl) and math.isfinite(fl) and fl < bl:
            loss_improved += 1

    return {
        "n": n,
        "improved_rate_by_ppl": ppl_improved / n,
        "improved_rate_by_loss": loss_improved / n,
        "avg_base_ppl": sum(base_ppls) / n,
        "avg_final_ppl": sum(final_ppls) / n,
        "avg_base_loss": sum(base_losses) / n,
        "avg_final_loss": sum(final_losses) / n,
    }


def main(cfg_path: str):
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f)

    input_jsonl = cfg["dataset"]["input_jsonl"]
    output_jsonl = cfg["outputs"]["out_jsonl"]
    debug_jsonl = cfg["outputs"]["debug_jsonl"]

    rows = _load_jsonl(input_jsonl)
    done_ids = _load_done_ids(output_jsonl)

    student = StudentScorer(StudentCfg(**cfg["student"]))
    teacher = TeacherLLM(TeacherCfg(**cfg["teacher"]))
    runner = ExistingCotGapAwareRunner(GapAwareCfg(**cfg["gapaware"]), student=student, teacher=teacher)

    os.makedirs(os.path.dirname(output_jsonl) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(debug_jsonl) or ".", exist_ok=True)

    fout = open(output_jsonl, "a", encoding="utf-8")
    fdbg = open(debug_jsonl, "a", encoding="utf-8")

    try:
        todo = []
        for i, item in enumerate(rows):
            idx = int(item.get("orig_idx", i))
            if idx in done_ids:
                continue
            todo.append((idx, item))

        print(f"[fix-existing] total={len(rows)} todo={len(todo)} done={len(done_ids)}")
        pbar = tqdm(todo, total=len(todo), desc="Fix existing COT (strict)")

        saved_rows: List[Dict[str, Any]] = []

        for idx, item in pbar:
            question = str(item.get("question", "") or "").strip()
            existing_cot = _extract_existing_cot(item).strip()

            if not question or not existing_cot:
                continue

            gold_answer = _extract_gold_answer(item, existing_cot)

            try:
                res = runner.run_one_existing(question, gold_answer, existing_cot)

                base_score = res.get("base", {}).get("score", {})
                final_score = res.get("final", {}).get("score", {})

                final_steps = res.get("final", {}).get("steps", [])
                fixed_cot = existing_cot if not final_steps else "\n".join(final_steps)

                debug_info = {
                    "orig_idx": idx,
                    "base_ppl": _safe_float(base_score.get("ppl", 0.0)),
                    "final_ppl": _safe_float(final_score.get("ppl", 0.0)),
                    "base_loss": _safe_float(base_score.get("loss", 0.0)),
                    "final_loss": _safe_float(final_score.get("loss", 0.0)),
                    "base_final_score": _safe_float(base_score.get("final_score", 0.0)),
                    "final_final_score": _safe_float(final_score.get("final_score", 0.0)),
                    "history_summary": res.get("history_summary", {}),
                }

                if not _final_fix_gate(existing_cot, fixed_cot, debug_info):
                    fixed_cot = existing_cot
                    debug_info["gate_rejected"] = True
                else:
                    debug_info["gate_rejected"] = False

                meta = {
                    "sample_id": item.get("sample_id", ""),
                    "orig_idx": idx,
                    "data_source": item.get("data_source", ""),
                    "ability": item.get("ability", ""),
                    "extra_info": item.get("extra_info", {}),
                }

                out_row = _make_train_record(question, fixed_cot, meta, debug_info)
                saved_rows.append(out_row)

                fout.write(json.dumps(out_row, ensure_ascii=False) + "\n")
                fout.flush()

                dbg_row = {
                    "orig_idx": idx,
                    "question": question,
                    "gold_answer": gold_answer,
                    "existing_cot": existing_cot,
                    "fixed_cot": fixed_cot,
                    "fix_debug": debug_info,
                    "raw_result": res,
                }
                fdbg.write(json.dumps(dbg_row, ensure_ascii=False) + "\n")
                fdbg.flush()

                pbar.set_postfix({
                    "bppl": f"{debug_info['base_ppl']:.3f}",
                    "fppl": f"{debug_info['final_ppl']:.3f}",
                    "rej": "Y" if debug_info["gate_rejected"] else "N",
                })

            except Exception as e:
                err = {
                    "orig_idx": idx,
                    "question": question,
                    "error": str(e),
                }
                fdbg.write(json.dumps(err, ensure_ascii=False) + "\n")
                fdbg.flush()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

    finally:
        fout.close()
        fdbg.close()

    final_rows = _load_jsonl(output_jsonl)
    summary = _build_metrics(final_rows)
    metrics_path = debug_jsonl + ".metrics.json"

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n===== Fix Existing Summary =====")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("Saved metrics to:", metrics_path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cfg",
        type=str,
        default="./configs/gapaware_fix_existing_qwen25_general_1p5b_solverv3.yaml",
    )
    args = parser.parse_args()

    main(args.cfg)