#gap_repro/analyze_fix_debug_v3_v6.py
import json
import math
import os
import re
from collections import Counter, defaultdict
from statistics import mean


V3_PATH = "/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_localfix_v3.jsonl"
V6_PATH = "/data1/xzh/gap_repro/data/srft_openr1_math_46k_fixed5000_gpt4omini_cot_localfix_v6_student_qwen25_math_1p5b.jsonl"


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def split_steps_from_answer(ans: str):
    text = (ans or "").replace("\r", "\n").strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    if not text:
        return []

    lines = [x.strip() for x in text.split("\n") if x.strip()]
    if len(lines) >= 4:
        return lines

    parts = re.split(r"(?=(?:^|\s)(?:Step\s*\d+[:.]|\d+[.)]))", text)
    parts = [x.strip() for x in parts if x.strip()]
    if len(parts) >= 4:
        return parts

    sents = re.split(r"(?<=[\.\!\?。])\s+", text)
    sents = [x.strip() for x in sents if x.strip()]
    return sents if sents else [text]


def bucket_rel_pos(x: float):
    if x < 0.2:
        return "0-20%"
    if x < 0.4:
        return "20-40%"
    if x < 0.6:
        return "40-60%"
    if x < 0.8:
        return "60-80%"
    return "80-100%"


def summarize(name, rows):
    action_counter = Counter()
    reason_counter = Counter()
    actual_model_counter = Counter()
    requested_model_counter = Counter()
    fallback_counter = Counter()
    pos_bucket_counter = Counter()

    target_idxs = []
    rel_positions = []
    base_n_steps_list = []
    final_n_steps_list = []
    delta_steps_list = []
    base_words_list = []
    final_words_list = []
    delta_words_list = []

    student_score_list = []
    student_risk_list = []
    keyness_list = []
    heur_list = []

    n_with_debug = 0
    n_student_aware = 0
    n_fallback_to_v3 = 0

    for row in rows:
        dbg = row.get("fix_debug", {})
        if not dbg:
            continue
        n_with_debug += 1

        action = str(dbg.get("action", "unknown"))
        reason = str(dbg.get("reason", "unknown"))
        fallback = bool(dbg.get("fallback", False))

        action_counter[action] += 1
        reason_counter[reason] += 1
        fallback_counter[str(fallback)] += 1

        req_model = dbg.get("requested_fix_model", None)
        act_model = dbg.get("actual_fix_model", None)
        if req_model:
            requested_model_counter[str(req_model)] += 1
        if act_model:
            actual_model_counter[str(act_model)] += 1

        t = dbg.get("target_step_idx", None)
        base_n = dbg.get("base_n_steps", None)
        final_n = dbg.get("final_n_steps", None)
        base_words = dbg.get("base_words", None)
        final_words = dbg.get("final_words", None)

        if isinstance(t, int):
            target_idxs.append(t)

        if isinstance(base_n, int):
            base_n_steps_list.append(base_n)
        if isinstance(final_n, int):
            final_n_steps_list.append(final_n)
        if isinstance(base_n, int) and isinstance(final_n, int):
            delta_steps_list.append(final_n - base_n)

        if isinstance(base_words, int):
            base_words_list.append(base_words)
        if isinstance(final_words, int):
            final_words_list.append(final_words)
        if isinstance(base_words, int) and isinstance(final_words, int):
            delta_words_list.append(final_words - base_words)

        if isinstance(t, int) and isinstance(base_n, int) and base_n > 1:
            rel = t / max(1, base_n - 1)
            rel_positions.append(rel)
            pos_bucket_counter[bucket_rel_pos(rel)] += 1

        tsd = dbg.get("target_select_debug", {})
        if isinstance(tsd, dict) and tsd:
            if tsd.get("reason") == "student_aware":
                n_student_aware += 1
            if tsd.get("fallback_to_v3", False):
                n_fallback_to_v3 += 1

            best_score = tsd.get("best_score", None)
            if isinstance(best_score, (int, float)):
                student_score_list.append(float(best_score))

            sr = tsd.get("student_risk", None)
            ky = tsd.get("keyness", None)
            hr = tsd.get("heur", None)
            bi = tsd.get("best_idx", None)

            if isinstance(sr, list) and isinstance(bi, int) and 0 <= bi < len(sr):
                try:
                    student_risk_list.append(float(sr[bi]))
                except Exception:
                    pass

            if isinstance(ky, list) and isinstance(bi, int) and 0 <= bi < len(ky):
                try:
                    keyness_list.append(float(ky[bi]))
                except Exception:
                    pass

            if isinstance(hr, list) and isinstance(bi, int) and 0 <= bi < len(hr):
                try:
                    heur_list.append(float(hr[bi]))
                except Exception:
                    pass

    def safe_mean(xs):
        return round(mean(xs), 4) if xs else None

    out = {
        "name": name,
        "n_rows": len(rows),
        "n_with_debug": n_with_debug,
        "action_counter": dict(action_counter),
        "reason_counter_top20": dict(reason_counter.most_common(20)),
        "fallback_counter": dict(fallback_counter),
        "requested_model_counter": dict(requested_model_counter),
        "actual_model_counter": dict(actual_model_counter),
        "target_pos_bucket_counter": dict(pos_bucket_counter),
        "avg_target_idx": safe_mean(target_idxs),
        "avg_target_rel_pos": safe_mean(rel_positions),
        "avg_base_n_steps": safe_mean(base_n_steps_list),
        "avg_final_n_steps": safe_mean(final_n_steps_list),
        "avg_delta_steps": safe_mean(delta_steps_list),
        "avg_base_words": safe_mean(base_words_list),
        "avg_final_words": safe_mean(final_words_list),
        "avg_delta_words": safe_mean(delta_words_list),
        "n_student_aware": n_student_aware,
        "n_fallback_to_v3": n_fallback_to_v3,
        "avg_student_best_score": safe_mean(student_score_list),
        "avg_student_risk_at_best": safe_mean(student_risk_list),
        "avg_keyness_at_best": safe_mean(keyness_list),
        "avg_heur_at_best": safe_mean(heur_list),
    }
    return out


def build_map(rows):
    mp = {}
    for r in rows:
        sid = str(r.get("sample_id", "")).strip()
        if sid:
            mp[sid] = r
    return mp


def compare_v3_v6(v3_rows, v6_rows, max_cases=20):
    v3_map = build_map(v3_rows)
    v6_map = build_map(v6_rows)

    shared = sorted(set(v3_map.keys()) & set(v6_map.keys()))
    changed_target_cases = []
    changed_action_cases = []
    fallback_v6_cases = []
    model_switched_cases = []

    for sid in shared:
        a = v3_map[sid]
        b = v6_map[sid]

        da = a.get("fix_debug", {})
        db = b.get("fix_debug", {})

        ta = da.get("target_step_idx", None)
        tb = db.get("target_step_idx", None)
        aa = da.get("action", None)
        ab = db.get("action", None)

        if ta != tb and len(changed_target_cases) < max_cases:
            changed_target_cases.append({
                "sample_id": sid,
                "question": a.get("question", "")[:220],
                "v3_target": ta,
                "v6_target": tb,
                "v3_action": aa,
                "v6_action": ab,
            })

        if aa != ab and len(changed_action_cases) < max_cases:
            changed_action_cases.append({
                "sample_id": sid,
                "question": a.get("question", "")[:220],
                "v3_action": aa,
                "v6_action": ab,
            })

        if db.get("fallback", False) and len(fallback_v6_cases) < max_cases:
            fallback_v6_cases.append({
                "sample_id": sid,
                "question": b.get("question", "")[:220],
                "reason": db.get("reason", ""),
                "target_step_idx": db.get("target_step_idx", None),
            })

        if db.get("actual_fix_model", "") != db.get("requested_fix_model", "") and len(model_switched_cases) < max_cases:
            model_switched_cases.append({
                "sample_id": sid,
                "question": b.get("question", "")[:220],
                "requested_fix_model": db.get("requested_fix_model", ""),
                "actual_fix_model": db.get("actual_fix_model", ""),
            })

    return {
        "n_shared": len(shared),
        "changed_target_cases": changed_target_cases,
        "changed_action_cases": changed_action_cases,
        "fallback_v6_cases": fallback_v6_cases,
        "model_switched_cases": model_switched_cases,
    }


def main():
    v3_rows = load_jsonl(V3_PATH)
    v6_rows = load_jsonl(V6_PATH)

    report = {
        "v3_summary": summarize("v3", v3_rows),
        "v6_summary": summarize("v6_student_1p5b", v6_rows),
        "compare": compare_v3_v6(v3_rows, v6_rows, max_cases=20),
    }

    out_path = "/data1/xzh/gap_repro/out/analyze_fix_debug_v3_v6_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nSaved to: {out_path}")


if __name__ == "__main__":
    main()