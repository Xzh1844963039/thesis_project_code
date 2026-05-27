#gap_repro/run_gapaware.py
import os
import sys
import json
import math
from typing import Any, Dict, List, Set

import yaml
from tqdm import tqdm

THIS_DIR = os.path.abspath(os.path.dirname(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

PROJ_ROOT = os.path.abspath(os.path.join(THIS_DIR, ".."))
if PROJ_ROOT not in sys.path:
    sys.path.insert(0, PROJ_ROOT)

from src.data_io import load_pairs
from src.teacher_api import TeacherCfg, TeacherLLM
from src.student_scorer import StudentCfg, StudentScorer
from src.gapaware_pipeline import GapAwareCfg, GapAwareRunner
from src.metrics import build_summary


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
        if math.isnan(v):
            return default
        return v
    except Exception:
        return default


def _load_rows_from_jsonl(out_path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not os.path.exists(out_path):
        return rows
    with open(out_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    return rows


def _load_done_ids(out_path: str) -> Set[int]:
    done: Set[int] = set()
    if not os.path.exists(out_path):
        return done
    with open(out_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if "id" in obj:
                    done.add(int(obj["id"]))
            except Exception:
                continue
    return done


def _student_model_tag(model_path: str) -> str:
    mp = (model_path or "").strip()

    # Math 专项
    if "Qwen2.5-Math-1.5B-Instruct" in mp:
        return "qwen25_1p5b"
    if "Qwen2.5-Math-7B-Instruct" in mp:
        return "qwen25_7b"

    # 通用 Instruct
    if "Qwen2.5-1.5B-Instruct" in mp:
        return "qwen25_1p5b"
    if "Qwen2.5-7B-Instruct" in mp:
        return "qwen25_7b"

    if "Qwen1.5-1.8B-Chat" in mp:
        return "qwen15_1p8b_chat"

    return "unknown_model"


def _validate_cfg(cfg: Dict[str, Any], cfg_path: str) -> None:
    dataset = cfg.get("dataset", {})
    student = cfg.get("student", {})
    outputs = cfg.get("outputs", {})

    split = str(dataset.get("split", "")).lower()
    max_samples = int(dataset.get("max_samples", -1))
    model_path = str(student.get("model_path", ""))
    out_jsonl = str(outputs.get("out_jsonl", ""))

    if not split:
        raise ValueError(f"[cfg error] dataset.split missing in {cfg_path}")
    if not model_path:
        raise ValueError(f"[cfg error] student.model_path missing in {cfg_path}")
    if not out_jsonl:
        raise ValueError(f"[cfg error] outputs.out_jsonl missing in {cfg_path}")

    model_tag = _student_model_tag(model_path)

    # 允许 Math 专项 + 通用 Qwen2.5 Instruct
    if model_tag not in ("qwen25_1p5b", "qwen25_7b"):
        raise ValueError(
            f"[cfg error] unexpected student.model_path in {cfg_path}: {model_path}\n"
            f"Expected one of:\n"
            f"  - Qwen2.5-Math-1.5B-Instruct\n"
            f"  - Qwen2.5-Math-7B-Instruct\n"
            f"  - Qwen2.5-1.5B-Instruct\n"
            f"  - Qwen2.5-7B-Instruct"
        )

    if split == "train":
        if "test" in os.path.basename(out_jsonl).lower():
            raise ValueError(
                f"[cfg error] split=train but out_jsonl looks like test file:\n{out_jsonl}"
            )
        if max_samples > 0 and max_samples < 1000:
            print(
                f"[warn] split=train but max_samples={max_samples} looks small. "
                f"If this is intentional, ignore this warning."
            )

    if split == "test":
        if "train" in os.path.basename(out_jsonl).lower():
            raise ValueError(
                f"[cfg error] split=test but out_jsonl looks like train file:\n{out_jsonl}"
            )

    lower_name = os.path.basename(out_jsonl).lower()
    if model_tag == "qwen25_1p5b" and "7b" in lower_name:
        raise ValueError(
            f"[cfg error] 1.5B student config is writing to a 7B-looking filename:\n{out_jsonl}"
        )
    if model_tag == "qwen25_7b" and "1p5b" in lower_name:
        raise ValueError(
            f"[cfg error] 7B student config is writing to a 1.5B-looking filename:\n{out_jsonl}"
        )

def main(cfg_path: str = "./configs/gapaware.yaml"):
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f)

    _validate_cfg(cfg, cfg_path)

    pairs = load_pairs(cfg["dataset"])

    student = StudentScorer(StudentCfg(**cfg["student"]))
    teacher = TeacherLLM(TeacherCfg(**cfg["teacher"]))
    runner = GapAwareRunner(GapAwareCfg(**cfg["gapaware"]), student=student, teacher=teacher)

    out_path = cfg["outputs"]["out_jsonl"]
    print(f"[gapaware] using out_jsonl = {out_path}")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    metrics_path = out_path + ".metrics.json"

    done_ids = _load_done_ids(out_path)
    n_done = len(done_ids)

    print(
        f"[gapaware] start: total={len(pairs)} already_done={n_done} "
        f"metric={cfg['gapaware'].get('selection_metric','ppl')} "
        f"require_improve={cfg['gapaware'].get('require_improve', True)} "
        f"max_rounds={cfg['gapaware'].get('max_rounds', 2)} topk_gaps={cfg['gapaware'].get('topk_gaps', 2)}"
    )
    print(f"[gapaware] RESUME enabled. Output (append): {out_path}")

    fout = open(out_path, "a", encoding="utf-8")

    try:
        todo = [ex for ex in pairs if int(ex["id"]) not in done_ids]
        pbar = tqdm(todo, desc="Gap-aware loop (resume)", total=len(todo))

        for ex in pbar:
            ex_id = int(ex["id"])

            res = runner.run_one(ex["question"], ex["answer"])
            res["id"] = ex_id

            b_loss = _safe_float(res.get("base", {}).get("score", {}).get("loss", 0.0))
            f_loss = _safe_float(res.get("final", {}).get("score", {}).get("loss", 0.0))
            b_ppl = _safe_float(res.get("base", {}).get("score", {}).get("ppl", 0.0))
            f_ppl = _safe_float(res.get("final", {}).get("score", {}).get("ppl", 0.0))

            d_loss = f_loss - b_loss
            d_ppl = f_ppl - b_ppl
            res["delta"] = {"loss": d_loss, "ppl": d_ppl}

            fout.write(json.dumps(res, ensure_ascii=False) + "\n")
            fout.flush()

            improved = (math.isfinite(b_ppl) and math.isfinite(f_ppl) and (f_ppl < b_ppl))
            print(
                f"[id={ex_id}] "
                f"base_ppl={b_ppl:.4f} final_ppl={f_ppl:.4f} delta_ppl={d_ppl:+.4f}  "
                f"base_loss={b_loss:.4f} final_loss={f_loss:.4f} delta_loss={d_loss:+.4f}  "
                f"improved={'Y' if improved else 'N'}"
            )

    finally:
        fout.close()

        rows_all = _load_rows_from_jsonl(out_path)
        summary = build_summary("gapaware", rows_all)

        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        print("\n===== Summary (gapaware) =====")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print("Saved metrics to:", metrics_path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", type=str, default="./configs/gapaware.yaml")
    args = parser.parse_args()

    main(args.cfg)