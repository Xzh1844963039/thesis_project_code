#gap_repro/make_sft_from_gapaware_benchmark_chat_solverv3.py
import argparse
import json
import os
import random
from typing import Any, Dict, Iterable, List, Tuple

SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."


def iter_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception:
                continue


def join_steps(steps: List[str]) -> str:
    return "\n".join([s.strip() for s in steps if s and s.strip()]).strip()


def train_dev_split(examples: List[Dict], dev_ratio: float = 0.1, seed: int = 42) -> Tuple[List[Dict], List[Dict]]:
    rng = random.Random(seed)
    idx = list(range(len(examples)))
    rng.shuffle(idx)
    n_dev = max(1, int(len(idx) * dev_ratio)) if len(idx) > 1 else 0
    dev_idx = set(idx[:n_dev])

    train, dev = [], []
    for i, ex in enumerate(examples):
        (dev if i in dev_idx else train).append(ex)
    return train, dev


def save_jsonl(rows: List[Dict], path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _assistant_text(reasoning: str, gold: str) -> str:
    assistant = reasoning.strip()
    if "\\boxed{" not in assistant:
        assistant = assistant + f"\n\nTherefore, the final answer is \\boxed{{{gold}}}."
    return assistant


def _has_solver_edit(row: Dict[str, Any]) -> bool:
    hq = row.get("final_quality", {}) or {}
    hs = row.get("history_summary", {}) or {}
    if bool(hq.get("has_solver_edit", False)):
        return True
    if bool(hs.get("has_solver_edit", False)):
        return True
    all_types = hs.get("all_edit_types", []) or []
    return any(x in {"strategy_explicit", "pivot_highlight", "branch_reject", "sanity_check_insert"} for x in all_types)


def _is_high_value_final(
    row: Dict[str, Any],
    *,
    min_gap_reduction: float,
    require_solver_edit: bool,
    require_recover_nondecrease: bool,
    require_structure_change: bool,
) -> bool:
    q = row.get("final_quality", {}) or {}
    if require_recover_nondecrease and float(q.get("recover_delta", 0.0)) < 0.0:
        return False
    if require_structure_change and (not bool(q.get("structure_changed", False))):
        return False
    if require_solver_edit and (not _has_solver_edit(row)):
        return False
    if float(q.get("max_gap_reduction", 0.0)) < float(min_gap_reduction):
        return False
    return bool(row.get("final_for_sft", False))


def make_examples(
    gapaware_jsonl: str,
    *,
    mode: str,
    min_gap_reduction: float,
    require_solver_edit: bool,
    require_recover_nondecrease: bool,
    require_structure_change: bool,
) -> List[Dict]:
    assert mode in ("base", "final")
    out: List[Dict] = []

    for r in iter_jsonl(gapaware_jsonl):
        q = (r.get("question") or "").strip()
        gold = (r.get("gold_answer") or "").strip()
        if not q or not gold:
            continue

        if mode == "base":
            steps = (((r.get("base") or {}).get("steps")) or [])
            if not isinstance(steps, list) or len(steps) == 0:
                continue
            reasoning = join_steps(steps)
            if not reasoning:
                continue
            out.append(
                {
                    "id": r.get("id", None),
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": q},
                        {"role": "assistant", "content": _assistant_text(reasoning, gold)},
                    ],
                    "source_mode": "base",
                }
            )
        else:
            if not _is_high_value_final(
                r,
                min_gap_reduction=min_gap_reduction,
                require_solver_edit=require_solver_edit,
                require_recover_nondecrease=require_recover_nondecrease,
                require_structure_change=require_structure_change,
            ):
                continue

            steps = (((r.get("final") or {}).get("steps")) or [])
            if not isinstance(steps, list) or len(steps) == 0:
                continue
            reasoning = join_steps(steps)
            if not reasoning:
                continue
            out.append(
                {
                    "id": r.get("id", None),
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": q},
                        {"role": "assistant", "content": _assistant_text(reasoning, gold)},
                    ],
                    "source_mode": "final_high_value",
                }
            )

    return out


def mix_base_and_final(
    base_rows: List[Dict],
    final_rows: List[Dict],
    *,
    final_ratio: float,
    seed: int,
) -> List[Dict]:
    if not final_rows:
        return base_rows

    rng = random.Random(seed)
    final_rows = final_rows[:]
    base_rows = base_rows[:]
    rng.shuffle(final_rows)
    rng.shuffle(base_rows)

    n_final = len(final_rows)
    n_base = int(round(n_final * (1.0 - final_ratio) / max(final_ratio, 1e-8)))
    n_base = max(0, min(n_base, len(base_rows)))

    mixed = final_rows + base_rows[:n_base]
    rng.shuffle(mixed)
    return mixed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gapaware_jsonl", required=True)
    p.add_argument("--out_prefix", required=True)
    p.add_argument("--dev_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--min_gap_reduction", type=float, default=0.03)
    p.add_argument("--require_solver_edit", action="store_true")
    p.add_argument("--no_require_solver_edit", action="store_true")
    p.add_argument("--require_recover_nondecrease", action="store_true")
    p.add_argument("--no_require_recover_nondecrease", action="store_true")
    p.add_argument("--require_structure_change", action="store_true")
    p.add_argument("--no_require_structure_change", action="store_true")

    p.add_argument("--mix_base_into_final", action="store_true")
    p.add_argument("--final_ratio", type=float, default=0.7)
    args = p.parse_args()

    require_solver_edit = True
    require_recover_nondecrease = True
    require_structure_change = True

    if args.no_require_solver_edit:
        require_solver_edit = False
    elif args.require_solver_edit:
        require_solver_edit = True

    if args.no_require_recover_nondecrease:
        require_recover_nondecrease = False
    elif args.require_recover_nondecrease:
        require_recover_nondecrease = True

    if args.no_require_structure_change:
        require_structure_change = False
    elif args.require_structure_change:
        require_structure_change = True

    base_examples = make_examples(
        args.gapaware_jsonl,
        mode="base",
        min_gap_reduction=args.min_gap_reduction,
        require_solver_edit=require_solver_edit,
        require_recover_nondecrease=require_recover_nondecrease,
        require_structure_change=require_structure_change,
    )

    final_examples = make_examples(
        args.gapaware_jsonl,
        mode="final",
        min_gap_reduction=args.min_gap_reduction,
        require_solver_edit=require_solver_edit,
        require_recover_nondecrease=require_recover_nondecrease,
        require_structure_change=require_structure_change,
    )

    final_train_source = final_examples
    if args.mix_base_into_final:
        final_train_source = mix_base_and_final(
            base_examples,
            final_examples,
            final_ratio=args.final_ratio,
            seed=args.seed,
        )

    base_train, base_dev = train_dev_split(base_examples, dev_ratio=args.dev_ratio, seed=args.seed)
    final_train, final_dev = train_dev_split(final_train_source, dev_ratio=args.dev_ratio, seed=args.seed)

    save_jsonl(base_train, f"{args.out_prefix}.base.train.jsonl")
    save_jsonl(base_dev, f"{args.out_prefix}.base.dev.jsonl")
    save_jsonl(final_train, f"{args.out_prefix}.final.train.jsonl")
    save_jsonl(final_dev, f"{args.out_prefix}.final.dev.jsonl")

    print(f"[base] total={len(base_examples)} train={len(base_train)} dev={len(base_dev)}")
    print(f"[final_high_value] total={len(final_examples)}")
    print(f"[final_train_source] total={len(final_train_source)} train={len(final_train)} dev={len(final_dev)}")


if __name__ == "__main__":
    main()