import os, json, math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PATH = "./out/gapaware_gsm8k.jsonl"   # 改这里
OUTDIR = "./figs"
os.makedirs(OUTDIR, exist_ok=True)

def safe_get(d, path, default=None):
    cur = d
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur

rows = []
with open(PATH, "r", encoding="utf-8") as f:
    for line in f:
        line=line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except:
            pass

# -------------------------
# 样本级表
# -------------------------
data = []
for r in rows:
    i = r.get("id")
    bp = safe_get(r, ["base","score","ppl"])
    fp = safe_get(r, ["final","score","ppl"])
    bl = safe_get(r, ["base","score","loss"])
    fl = safe_get(r, ["final","score","loss"])
    dp = safe_get(r, ["delta","ppl"], None)
    dl = safe_get(r, ["delta","loss"], None)

    if bp is None or fp is None:
        continue
    if dp is None: dp = fp - bp
    if dl is None and bl is not None and fl is not None: dl = fl - bl

    improved = int(np.isfinite(bp) and np.isfinite(fp) and fp < bp)
    data.append({
        "id": i, "base_ppl": float(bp), "final_ppl": float(fp),
        "delta_ppl": float(dp),
        "base_loss": None if bl is None else float(bl),
        "final_loss": None if fl is None else float(fl),
        "delta_loss": None if dl is None else float(dl),
        "improved": improved
    })

df = pd.DataFrame(data).dropna(subset=["base_ppl","final_ppl","delta_ppl"])
df = df[np.isfinite(df["base_ppl"]) & np.isfinite(df["final_ppl"]) & np.isfinite(df["delta_ppl"])].copy()
df.sort_values("id", inplace=True)

print("Loaded:", len(df), "examples")

# -------------------------
# 图1：配对散点 + y=x
# -------------------------
plt.figure(figsize=(6,6))
plt.scatter(df["base_ppl"], df["final_ppl"], s=18, alpha=0.7)
mx = max(df["base_ppl"].max(), df["final_ppl"].max())
mn = min(df["base_ppl"].min(), df["final_ppl"].min())
plt.plot([mn, mx], [mn, mx], linestyle="--")
plt.xlabel("Base PPL")
plt.ylabel("Final PPL")
plt.title("Paired Scatter: Base vs Final (below diagonal = improved)")
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "01_paired_scatter.png"), dpi=220)
plt.close()

# -------------------------
# 图2：按 base 难度分桶：improved rate + avg delta
# -------------------------
df2 = df.copy()
df2["bucket"] = pd.qcut(df2["base_ppl"], q=5, duplicates="drop")
grp = df2.groupby("bucket").agg(
    n=("id","count"),
    improved_rate=("improved","mean"),
    avg_delta=("delta_ppl","mean"),
    med_delta=("delta_ppl","median"),
    avg_base=("base_ppl","mean"),
).reset_index()

x = np.arange(len(grp))
plt.figure(figsize=(10,4))
plt.bar(x-0.18, grp["improved_rate"], width=0.36)
plt.ylabel("Improved rate")
plt.xticks(x, [f"{b.left:.2f}-{b.right:.2f}" for b in grp["bucket"]], rotation=20, ha="right")
plt.title("Improved Rate by Base-PPL Difficulty Bucket")
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "02_bucket_improved_rate.png"), dpi=220)
plt.close()

plt.figure(figsize=(10,4))
plt.bar(x, grp["avg_delta"])
plt.axhline(0, linestyle="--")
plt.ylabel("Avg delta_ppl (final - base)")
plt.xticks(x, [f"{b.left:.2f}-{b.right:.2f}" for b in grp["bucket"]], rotation=20, ha="right")
plt.title("Average Delta by Difficulty Bucket (lower is better)")
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "03_bucket_avg_delta.png"), dpi=220)
plt.close()

# -------------------------
# 图3：ECDF of delta_ppl
# -------------------------
d = np.sort(df["delta_ppl"].values)
y = np.arange(1, len(d)+1) / len(d)
plt.figure(figsize=(7,4))
plt.plot(d, y)
plt.axvline(0, linestyle="--")
plt.xlabel("delta_ppl (final - base)")
plt.ylabel("ECDF")
plt.title("ECDF of Delta PPL (mass left of 0 = improved)")
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "04_ecdf_delta.png"), dpi=220)
plt.close()

# -------------------------
# 图4：Top-K 改善/退化条形图
# -------------------------
K = 15
best = df.nsmallest(K, "delta_ppl")[["id","delta_ppl"]]
worst = df.nlargest(K, "delta_ppl")[["id","delta_ppl"]]

plt.figure(figsize=(10,4))
plt.bar([str(x) for x in best["id"]], best["delta_ppl"])
plt.axhline(0, linestyle="--")
plt.title(f"Top {K} Best Improvements (most negative delta_ppl)")
plt.xlabel("id")
plt.ylabel("delta_ppl")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "05_top_best.png"), dpi=220)
plt.close()

plt.figure(figsize=(10,4))
plt.bar([str(x) for x in worst["id"]], worst["delta_ppl"])
plt.axhline(0, linestyle="--")
plt.title(f"Top {K} Worst Regressions (most positive delta_ppl)")
plt.xlabel("id")
plt.ylabel("delta_ppl")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "06_top_worst.png"), dpi=220)
plt.close()

# -------------------------
# Step-level 提取：每个样本取“最难一步”的 proxy
# 这里用 base.step_infos 的 max(step_entropy)、max(step_ppl)、min(delta_ans_ppl) 等
# -------------------------
def step_proxy(r, which="base"):
    infos = safe_get(r, [which, "step_infos"], [])
    if not isinstance(infos, list) or len(infos)==0:
        return None
    ent = [x.get("step_entropy", 0.0) for x in infos if isinstance(x, dict)]
    sppl = [x.get("step_ppl", 0.0) for x in infos if isinstance(x, dict)]
    dap = [x.get("delta_ans_ppl", 0.0) for x in infos if isinstance(x, dict)]
    # 解释：entropy高 / step_ppl高 代表该步学生更不确定；delta_ans_ppl 小甚至负说明这步没帮到答案预测
    return {
        "max_entropy": float(np.max(ent)) if len(ent) else 0.0,
        "max_step_ppl": float(np.max(sppl)) if len(sppl) else 0.0,
        "min_delta_ans_ppl": float(np.min(dap)) if len(dap) else 0.0,
        "n_steps": int(len(infos)),
    }

proxy = []
id2row = {r.get("id"): r for r in rows}
for _, row in df.iterrows():
    rid = row["id"]
    r = id2row.get(rid)
    if r is None:
        continue
    p = step_proxy(r, "base")
    if p is None:
        continue
    proxy.append({
        "id": rid,
        "delta_ppl": row["delta_ppl"],
        **p
    })

pdf = pd.DataFrame(proxy)
pdf = pdf[np.isfinite(pdf["delta_ppl"])].copy()

# -------------------------
# 图5：机制散点（proxy vs gain）
# -------------------------
def scatter(xcol, title, fname):
    plt.figure(figsize=(6,4.8))
    plt.scatter(pdf[xcol], pdf["delta_ppl"], s=18, alpha=0.7)
    plt.axhline(0, linestyle="--")
    plt.xlabel(xcol + " (base)")
    plt.ylabel("delta_ppl (final - base)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, fname), dpi=220)
    plt.close()

scatter("max_entropy", "Proxy vs Gain: max step_entropy (base)", "07_proxy_max_entropy_vs_gain.png")
scatter("max_step_ppl", "Proxy vs Gain: max step_ppl (base)", "08_proxy_max_step_ppl_vs_gain.png")
scatter("min_delta_ans_ppl", "Proxy vs Gain: min delta_ans_ppl (base)", "09_proxy_min_delta_ans_ppl_vs_gain.png")

print("✅ Saved figures to:", OUTDIR)
HEAT_N = 30          # 画多少条样本
MAX_STEPS = 25       # 每条样本最多画多少步（多了截断）

# 从原始 rows 里取 step_infos
id2raw = {r.get("id"): r for r in rows}

# 选样本：按 base_ppl 从大到小（难->易），取前 HEAT_N
cand = df[["id", "base_ppl"]].copy()
cand.sort_values("base_ppl", ascending=False, inplace=True)
sel_ids = cand["id"].head(HEAT_N).tolist()

def extract_entropy_matrix(which: str):
    """
    which in {"base","final"}
    return: (mat, step_counts)
    mat shape: [n_samples, MAX_STEPS], padding NaN
    """
    mat = np.full((len(sel_ids), MAX_STEPS), np.nan, dtype=float)
    step_counts = []
    for r_i, sid in enumerate(sel_ids):
        raw = id2raw.get(sid, {})
        infos = safe_get(raw, [which, "step_infos"], [])
        if not isinstance(infos, list):
            infos = []
        ent = []
        for x in infos:
            if isinstance(x, dict) and ("step_entropy" in x):
                try:
                    ent.append(float(x["step_entropy"]))
                except:
                    ent.append(np.nan)
        step_counts.append(len(ent))
        ent = ent[:MAX_STEPS]
        if len(ent) > 0:
            mat[r_i, :len(ent)] = np.array(ent, dtype=float)
    return mat, step_counts

base_mat, base_cnt = extract_entropy_matrix("base")
final_mat, final_cnt = extract_entropy_matrix("final")
diff_mat = final_mat - base_mat  # final - base（负值更好：entropy下降）

# y轴标签：id + base_ppl（方便你现场点名解释）
ylabels = []
for sid in sel_ids:
    bp = float(df.loc[df["id"]==sid, "base_ppl"].values[0])
    ylabels.append(f"id={sid}  base_ppl={bp:.2f}")

def plot_heatmap(mat, title, fname, center=None):
    plt.figure(figsize=(12, max(5, 0.28*len(sel_ids))))
    # 用 NaN mask 处理不同长度
    masked = np.ma.masked_invalid(mat)

    if center is None:
        im = plt.imshow(masked, aspect="auto", interpolation="nearest")
    else:
        # 差分图以 0 为中心更直观
        v = np.nanmax(np.abs(mat))
        im = plt.imshow(masked, aspect="auto", interpolation="nearest", vmin=-v, vmax=v)

    plt.colorbar(im, shrink=0.85)
    plt.title(title)
    plt.xlabel("Step index (1..MAX_STEPS)")
    plt.ylabel("Samples (hard -> easy by base_ppl)")
    plt.xticks(np.arange(MAX_STEPS), [str(i) for i in range(1, MAX_STEPS+1)], rotation=0)

    # ytick 太多会挤，<=35 条时显示；更多就不显示（你可以按需改）
    if len(sel_ids) <= 35:
        plt.yticks(np.arange(len(sel_ids)), ylabels)
    else:
        plt.yticks([])

    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, fname), dpi=220)
    plt.close()

plot_heatmap(base_mat,  f"Heatmap: BASE step_entropy (top {HEAT_N} hardest)",  "10_heatmap_base_entropy.png")
plot_heatmap(final_mat, f"Heatmap: FINAL step_entropy (top {HEAT_N} hardest)", "11_heatmap_final_entropy.png")
plot_heatmap(diff_mat,  f"Heatmap: (FINAL - BASE) step_entropy  (negative=better)", "12_heatmap_diff_entropy_final_minus_base.png", center=0)

print("✅ Heatmaps saved:", os.path.join(OUTDIR, "10/11/12_*.png"))