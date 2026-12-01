#!/usr/bin/env python3
"""Make the report/slide figures from the JSON results in course/ (run run_block_diffusion_eval.py first)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)


def load(name):
    with open(os.path.join(HERE, name)) as f:
        return json.load(f)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name), dpi=160)
    plt.close(fig)
    print("  wrote course/figures/" + name)


# Fig 1: required evaluation, total time AR vs BD
req = load("required_evaluation_results.json")
fig, ax = plt.subplots(figsize=(6.5, 3.8))
labels = [f"B={r['batch_size']}\nO={r['output_len']}" for r in req]
x = range(len(req))
ax.bar([i - 0.2 for i in x], [r["ar"]["total_time_s"] for r in req], 0.4, label="Autoregressive")
ax.bar([i + 0.2 for i in x], [r["bd"]["total_time_s"] for r in req], 0.4, label="Block diffusion (b=8, R=4)")
for i, r in enumerate(req):
    ax.text(i, max(r["ar"]["total_time_s"], r["bd"]["total_time_s"]) * 1.02, f"{r['speedup_total']:.2f}x", ha="center", fontsize=8)
ax.set_xticks(list(x)); ax.set_xticklabels(labels); ax.set_ylabel("Total time (s)")
ax.set_ylim(0, max(r["ar"]["total_time_s"] for r in req) * 1.5)
ax.set_title("Required evaluation, Llama-3.1-8B, A100-80GB, prompt 512"); ax.legend()
save(fig, "fig1_required_total_time.png")

# Fig 2: batch scaling speedup, A100 vs H100
hw = load("case_study_hardware.json")
fig, ax = plt.subplots(figsize=(6.5, 3.8))
for name in sorted({r["hardware"] for r in hw}):
    rows = [r for r in hw if r["hardware"] == name]
    ax.plot([r["batch_size"] for r in rows], [r["speedup_total"] for r in rows], marker="o", label=name.replace(".yaml", ""))
ax.axhline(1.0, color="k", lw=0.8); ax.set_xscale("log", base=2)
ax.set_xticks([1, 8, 16, 32, 64, 128]); ax.set_xticklabels([1, 8, 16, 32, 64, 128])
ax.set_xlabel("Batch size"); ax.set_ylabel("Speedup over AR (total time)")
ax.set_title("Block diffusion (b=8, R=4): speedup vs batch size"); ax.legend(fontsize=8)
save(fig, "fig2_batch_scaling_hardware.png")

# Fig 3: (b, R) x batch heatmaps
grid = load("case_study_param_sweep.json")["grid"]
batches = sorted({g["batch_size"] for g in grid})
pairs = sorted({(g["block_size"], g["refine_rounds"]) for g in grid})
fig, ax = plt.subplots(figsize=(6.5, 4.2))
mat = [[next(g["speedup_total"] for g in grid if (g["block_size"], g["refine_rounds"], g["batch_size"]) == (b, R, B)) for B in batches]
       for b, R in pairs]
im = ax.imshow(mat, cmap="RdYlGn", norm=TwoSlopeNorm(vmin=0.4, vcenter=1.0, vmax=3.0), aspect="auto")
ax.set_xticks(range(len(batches))); ax.set_xticklabels(batches); ax.set_yticks(range(len(pairs)))
ax.set_yticklabels([f"b={b}, R={R}" for b, R in pairs]); ax.set_xlabel("Batch size")
for i, row in enumerate(mat):
    for j, v in enumerate(row):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7)
fig.colorbar(im, label="Speedup over AR (>=3.0 saturated; <1 = slower)"); ax.set_title("(b, R) sweep: speedup over AR (prompt 512, output 128)")
save(fig, "fig3_param_sweep_heatmap.png")

# Fig 4: context sweep
ctx = load("case_study_context_sweep.json")
fig, ax = plt.subplots(figsize=(6.5, 3.8))
for B in sorted({r["batch_size"] for r in ctx}):
    rows = [r for r in ctx if r["batch_size"] == B]
    ax.plot([r["prompt_len"] for r in rows], [r["speedup_total"] for r in rows], marker="o", label=f"B={B}")
ax.axhline(1.0, color="k", lw=0.8); ax.set_xscale("log", base=2)
ax.set_xlabel("Prompt length"); ax.set_ylabel("Speedup over AR (total time)")
ax.set_title("Context-length sweep (b=8, R=4)"); ax.legend()
save(fig, "fig4_context_sweep.png")

# Fig 5: speedup vs passes per block (proxy for early stopping)
rows = load("case_study_passes.json")["rows"]
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
for ax, b in zip(axes, sorted({r["block_size"] for r in rows})):
    for B in sorted({r["batch_size"] for r in rows}):
        pts = sorted((r["passes_per_block"], r["speedup_total"]) for r in rows if r["block_size"] == b and r["batch_size"] == B)
        ax.plot([p for p, _ in pts], [v for _, v in pts], marker="o", label=f"B={B}")
    ax.axhline(1.0, color="k", lw=0.8); ax.set_xlabel("Passes per block (R+1)"); ax.set_title(f"b={b}")
axes[0].set_ylabel("Speedup over AR"); axes[0].legend(fontsize=8)
axes[0].set_yscale("log"); axes[0].set_yticks([0.5, 1, 2, 4, 8, 16]); axes[0].set_yticklabels(["0.5", "1", "2", "4", "8", "16"])
fig.suptitle("Speedup over AR vs passes per block (log scale)")
save(fig, "fig5_passes_per_block.png")
