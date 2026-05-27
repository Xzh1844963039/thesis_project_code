#gap_repro/run_gapaware_fix_existing_fast.py
import os
import sys
import gc
import json
import math
from typing import Any, Dict, List, Set

import yaml
import torch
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
from src.step_metrics import split_to_steps, join_steps, analyze_steps_with_student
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


def _load_done_ids(out_path: str) -> Set[str]:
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
                sid = str(obj.get("sample_id", "")).strip()
                if sid:
                    done.add(sid)
            except Exception:
                continue
    return done


def _extract_existing_cot(item: Dict[str, Any]) -> str:
    ans = str(item.get("answer", "") or "").strip()
    if ans:
        return ans

    txt = str(item.get("text", "") or "")
    marker = "<|im_start|>assistant"
    if marker in txt:
        pos = txt.find(marker)
        tail = txt[pos + len(marker):].strip()
        if tail.startswith("Answer:"):
            tail = tail[len("Answer:"):].strip()
        return tail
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


class FastExistingCotFixer:
    """
    轻量版：
    - 只分析一次 step_infos
    - 只修 1 个最可疑 step
    - teacher 只给一轮 candidates
    - 不做 recoverability / global pass / 多轮搜索
    """

    def __init__(self, cfg: Dict[str, Any]):
        self.student = StudentScorer(StudentCfg(**cfg["student"]))
        self.teacher = TeacherLLM(TeacherCfg(**cfg["teacher"]))
        self.runner = GapAwareRunner(GapAwareCfg(**cfg["gapaware"]), student=self.student, teacher=self.teacher)
        self.cfg = cfg

    def _simple_reasoning_score(self, q: str, steps: List[str], gold_answer: str) -> Dict[str, float]:
        """
        比原版 _score_reasoning 轻很多：
        只看最终 answer loss / ppl，加一个很轻的长度和锚点惩罚
        """
        reasoning = join_steps(steps)
        ans_sc = self.student.score_answer(q, reasoning, gold_answer)

        loss = _safe_float(ans_sc.get("loss", 0.0), 1e9)
        ppl = _safe_float(ans_sc.get("ppl", 0.0), 1e9)

        text = reasoning
        n_words = len(text.split())
        n_steps = len(steps)

        redundancy_pen = max(0.0, (n_steps - 12) * 0.02) + max(0.0, (n_words - 500) / 500.0 * 0.05)
        anchor_bonus = 0.1 if "\\boxed{" in text else 0.0

        final_score = loss + 0.08 * math.log(max(1.0, ppl)) + redundancy_pen - anchor_bonus
        return {
            "loss": loss,
            "ppl": ppl,
            "redundancy_penalty": redundancy_pen,
            "answer_anchor_bonus": anchor_bonus,
            "final_score": final_score,
        }

    def run_one_existing(self, q: str, gold_answer: str, existing_cot: str) -> Dict[str, Any]:
        base_steps = split_to_steps(existing_cot, max_steps=80)
        base_steps = [self.runner._sanitize_step(s) for s in base_steps if self.runner._sanitize_step(s)]

        if not base_steps:
            fallback = self.runner._sanitize_step(existing_cot)
            base_steps = [fallback] if fallback else ["We solve the problem carefully and derive the final answer."]

        base_score = self._simple_reasoning_score(q, base_steps, gold_answer)

        step_infos = analyze_steps_with_student(
            self.student,
            q,
            base_steps,
            gold_answer,
            cons_samples=0,
        )

        if not step_infos:
            return {
                "question": q,
                "gold_answer": gold_answer,
                "base": {"steps": base_steps, "score": base_score},
                "final": {"steps": base_steps, "score": base_score},
                "delta": {
                    "loss": 0.0,
                    "ppl": 0.0,
                    "final_score": 0.0,
                },
            }

        target_scores, risks, keyness = self.runner._target_scores(base_steps, step_infos)
        if not target_scores:
            return {
                "question": q,
                "gold_answer": gold_answer,
                "base": {"steps": base_steps, "score": base_score},
                "final": {"steps": base_steps, "score": base_score},
                "delta": {
                    "loss": 0.0,
                    "ppl": 0.0,
                    "final_score": 0.0,
                },
            }

        # 只取一个最可疑 step
        t = max(range(len(target_scores)), key=lambda i: _safe_float(target_scores[i], 0.0))
        k = t + 1

        feedback = self.runner._student_feedback(step_infos[t], keyness[t])
        cand_pool = self.runner._teacher_candidates_once(q, base_steps, k, feedback)

        # 轻量化：最多只看 keep + 前两个候选
        cand_pool = cand_pool[:3]

        best_steps = base_steps
        best_score = dict(base_score)
        best_cand = {"type": "keep", "new_steps": [base_steps[t]]}

        for cand in cand_pool:
            try:
                new_steps, _span = self.runner._apply_candidate(base_steps, t, cand)
                sc = self._simple_reasoning_score(q, new_steps, gold_answer)

                # 轻量版保留一点原方法风格：锚点保留 + edit penalty
                anchor_bonus = self.runner._anchor_preservation_bonus(base_steps[t], cand.get("new_steps", []))
                edit_penalty = self.runner._edit_penalty(base_steps[t], cand.get("new_steps", []))
                sc["final_score"] = _safe_float(
                    sc["final_score"]
                    - 0.12 * anchor_bonus
                    + 0.10 * edit_penalty,
                    1e9,
                )

                if sc["final_score"] < best_score["final_score"]:
                    best_steps = new_steps
                    best_score = sc
                    best_cand = cand
            except Exception:
                continue

        # 可选：只对最后一步做一次轻量 anchor
        if best_steps:
            try:
                anchored = self.runner._anchor_last_step(q, best_steps)
                sc2 = self._simple_reasoning_score(q, anchored, gold_answer)
                if sc2["final_score"] < best_score["final_score"]:
                    best_steps = anchored
                    best_score = sc2
            except Exception:
                pass

        return {
            "question": q,
            "gold_answer": gold_answer,
            "base": {
                "steps": base_steps,
                "score": base_score,
            },
            "final": {
                "steps": best_steps,
                "score": best_score,
            },
            "delta": {
                "loss": _safe_float(best_score.get("loss", 0.0)) - _safe_float(base_score.get("loss", 0.0)),
                "ppl": _safe_float(best_score.get("ppl", 0.0)) - _safe_float(base_score.get("ppl", 0.0)),
                "final_score": _safe_float(best_score.get("final_score", 0.0)) - _safe_float(base_score.get("final_score", 0.0)),
            },
            "selected_candidate": best_cand,
            "target_step": k,
            "target_score": _safe_float(target_scores[t], 0.0),
            "target_risk": _safe_float(risks[t], 0.0) if t < len(risks) else 0.0,
            "target_keyness": _safe_float(keyness[t], 0.0) if t < len(keyness) else 0.0,
        }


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

    fixer = FastExistingCotFixer(cfg)

    os.makedirs(os.path.dirname(output_jsonl) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(debug_jsonl) or ".", exist_ok=True)

    print(f"[fix-existing-fast] input_jsonl = {input_jsonl}")
    print(f"[fix-existing-fast] out_jsonl   = {output_jsonl}")
    print(f"[fix-existing-fast] debug_jsonl = {debug_jsonl}")
    print(f"[fix-existing-fast] total       = {len(rows)}")
    print(f"[fix-existing-fast] already_done= {len(done_ids)}")

    todo = [x for x in rows if str(x.get('sample_id', '')).strip() not in done_ids]
    print(f"[fix-existing-fast] pending     = {len(todo)}")

    fout = open(output_jsonl, "a", encoding="utf-8")
    fdbg = open(debug_jsonl, "a", encoding="utf-8")

    try:
        pbar = tqdm(todo, desc="Gap-aware fix existing FAST", total=len(todo))
        for item in pbar:
            sample_id = str(item.get("sample_id", "")).strip()
            question = str(item.get("question", "")).strip()
            existing_cot = _extract_existing_cot(item).strip()
            gold_answer = _extract_gold_answer(item, existing_cot)

            if not sample_id or not question or not existing_cot or not gold_answer:
                print(f"[skip] sample_id={sample_id} missing required field")
                continue

            try:
                res = fixer.run_one_existing(question, gold_answer, existing_cot)
            except Exception as e:
                print(f"[error] sample_id={sample_id} failed: {e}")
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue

            final_steps = res.get("final", {}).get("steps", [])
            fixed_cot = existing_cot if not final_steps else "\n".join(final_steps)

            base_score = res.get("base", {}).get("score", {})
            final_score = res.get("final", {}).get("score", {})

            debug_info = {
                "base_ppl": _safe_float(base_score.get("ppl", 0.0)),
                "final_ppl": _safe_float(final_score.get("ppl", 0.0)),
                "delta_ppl": _safe_float(final_score.get("ppl", 0.0)) - _safe_float(base_score.get("ppl", 0.0)),
                "base_loss": _safe_float(base_score.get("loss", 0.0)),
                "final_loss": _safe_float(final_score.get("loss", 0.0)),
                "delta_loss": _safe_float(final_score.get("loss", 0.0)) - _safe_float(base_score.get("loss", 0.0)),
                "base_final_score": _safe_float(base_score.get("final_score", 0.0)),
                "final_final_score": _safe_float(final_score.get("final_score", 0.0)),
                "target_step": res.get("target_step", -1),
                "target_score": _safe_float(res.get("target_score", 0.0)),
                "target_risk": _safe_float(res.get("target_risk", 0.0)),
                "target_keyness": _safe_float(res.get("target_keyness", 0.0)),
                "selected_candidate": res.get("selected_candidate", {}),
            }

            out_row = _make_train_record(question, fixed_cot, item, debug_info)
            fout.write(json.dumps(out_row, ensure_ascii=False) + "\n")
            fout.flush()

            dbg_row = {
                "sample_id": sample_id,
                "question": question,
                "gold_answer": gold_answer,
                "existing_cot": existing_cot,
                "fixed_cot": fixed_cot,
                "raw_result": res,
            }
            fdbg.write(json.dumps(dbg_row, ensure_ascii=False) + "\n")
            fdbg.flush()

            improved = (
                math.isfinite(debug_info["base_ppl"])
                and math.isfinite(debug_info["final_ppl"])
                and debug_info["final_ppl"] < debug_info["base_ppl"]
            )

            print(
                f"[sample_id={sample_id}] "
                f"base_ppl={debug_info['base_ppl']:.4f} "
                f"final_ppl={debug_info['final_ppl']:.4f} "
                f"delta_ppl={debug_info['delta_ppl']:+.4f} "
                f"target_step={debug_info['target_step']} "
                f"improved={'Y' if improved else 'N'}"
            )

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    finally:
        fout.close()
        fdbg.close()

        rows_all = _load_jsonl(output_jsonl)
        metrics = _build_metrics(rows_all)
        metrics_path = output_jsonl + ".metrics.json"
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)

        print("\n===== Summary (fix-existing fast) =====")
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
        print("Saved metrics to:", metrics_path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", type=str, default="./configs/gapaware_fix_existing_qwen25_general_1p5b_fast.yaml")
    args = parser.parse_args()

    main(args.cfg)