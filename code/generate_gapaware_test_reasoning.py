import os
import sys
import json
import math
import re
import argparse
from typing import Any, Dict, List, Set

import yaml
from tqdm import tqdm

THIS_DIR = os.path.abspath(os.path.dirname(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

PROJ_ROOT = os.path.abspath(os.path.join(THIS_DIR, "."))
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

    if "Qwen2.5-Math-1.5B-Instruct" in mp:
        return "qwen25_math_1p5b"
    if "Qwen2.5-Math-7B-Instruct" in mp:
        return "qwen25_math_7b"
    if "Qwen1.5-1.8B-Chat" in mp:
        return "qwen15_1p8b_chat"

    base = os.path.basename(mp.rstrip("/"))
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", base)
    return base.lower()


def _resolve_out_jsonl(cfg: Dict[str, Any], cli_out_jsonl: str, split: str) -> str:
    """
    如果命令行或 yaml 里还是旧通用文件名，则自动补上 student 模型标签。
    如果本来就写了专门文件名，则保持不动。
    """
    student_model_path = cfg.get("student", {}).get("model_path", "")
    tag = _student_model_tag(student_model_path)

    out_path = cli_out_jsonl or cfg["outputs"]["out_jsonl"]
    base = os.path.basename(out_path)
    dirname = os.path.dirname(out_path) or "."

    split = (split or "test").lower()
    default_name = "gapaware_math_test.jsonl" if split.startswith("test") else "gapaware_math_train.jsonl"

    if base == default_name:
        stem = "gapaware_math_test" if split.startswith("test") else "gapaware_math_train"
        return os.path.join(dirname, f"{stem}_{tag}.jsonl")

    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", type=str, default="./configs/gapaware.yaml")
    parser.add_argument("--out_jsonl", type=str, default="./out/gapaware_math_test.jsonl")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--max_samples", type=int, default=-1)
    args = parser.parse_args()

    with open(args.cfg, "r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f)

    dataset_cfg = dict(cfg["dataset"])
    dataset_cfg["split"] = args.split
    if args.max_samples is not None and int(args.max_samples) > 0:
        dataset_cfg["max_samples"] = int(args.max_samples)

    pairs = load_pairs(dataset_cfg)

    student = StudentScorer(StudentCfg(**cfg["student"]))
    teacher = TeacherLLM(TeacherCfg(**cfg["teacher"]))
    runner = GapAwareRunner(GapAwareCfg(**cfg["gapaware"]), student=student, teacher=teacher)

    out_path = _resolve_out_jsonl(cfg, args.out_jsonl, args.split)
    print(f"[gapaware-test] resolved out_jsonl = {out_path}")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    metrics_path = out_path + ".metrics.json"

    done_ids = _load_done_ids(out_path)
    n_done = len(done_ids)

    print(
        f"[gapaware-test] start: split={args.split} total={len(pairs)} already_done={n_done} "
        f"metric={cfg['gapaware'].get('selection_metric','ppl')} "
        f"require_improve={cfg['gapaware'].get('require_improve', True)} "
        f"max_rounds={cfg['gapaware'].get('max_rounds', 2)} topk_gaps={cfg['gapaware'].get('topk_gaps', 2)}"
    )
    print(f"[gapaware-test] output (append): {out_path}")

    fout = open(out_path, "a", encoding="utf-8")

    try:
        todo = [ex for ex in pairs if int(ex["id"]) not in done_ids]
        pbar = tqdm(todo, desc="Generate test reasoning", total=len(todo))

        for ex in pbar:
            ex_id = int(ex["id"])
            q = ex["question"]
            gold = ex["answer"]

            res = runner.run_one(q, gold)

            res["id"] = ex_id
            res["question"] = q
            res["gold_answer"] = gold
            if "meta" in ex:
                res["meta"] = ex["meta"]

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
                f"base_ppl={b_ppl:.4f} final_ppl={f_ppl:.4f} delta_ppl={d_ppl:+.4f} "
                f"base_loss={b_loss:.4f} final_loss={f_loss:.4f} delta_loss={d_loss:+.4f} "
                f"improved={'Y' if improved else 'N'}"
            )

    finally:
        fout.close()

        rows_all = _load_rows_from_jsonl(out_path)
        summary = build_summary("gapaware_test_reasoning", rows_all)

        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        print("\n===== Summary (gapaware test reasoning) =====")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print("Saved metrics to:", metrics_path)


if __name__ == "__main__":
    main()