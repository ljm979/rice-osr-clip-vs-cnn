# -*- coding: utf-8 -*-
"""G1_coarse 专项分析 — 仅从日志提取的 5/6 LOCO 数据"""
import json, os, sys
import numpy as np
from pathlib import Path

os.environ["PYTHONIOENCODING"] = "utf-8"

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

OUTPUT_DIR = Path(__file__).parent / "output"
FIG_DIR = OUTPUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

CLASS_CN = {
    "Brown_Spot":       "Brown Spot",
    "Leaf_Blast":       "Leaf Blast",
    "Neck_Blast":       "Neck Blast",
    "Bacterial_Blight": "Bact. Blight",
    "Tungro":           "Tungro",
    "Healthy":          "Healthy",
}

# ── G1 数据 ─────────────────────────────────────────────────────────────
g1_data = {
    "Brown_Spot":       0.3645,
    "Leaf_Blast":       0.4257,
    "Neck_Blast":       0.6076,
    "Bacterial_Blight": 0.7075,
    "Tungro":           0.5178,
    "Healthy":          None,  # CRASHED
}

present = {k: v for k, v in g1_data.items() if v is not None}
vals = list(present.values())
classes = list(present.keys())

print("=" * 60)
print("G1 (Coarse) Baseline Results — 5/6 LOCO")
print("=" * 60)
print(f"\nMissing: Healthy (crashed)")
print(f"N = {len(vals)} classes")
print(f"\nMean AUROC:  {np.mean(vals):.4f}")
print(f"Median AUROC: {np.median(vals):.4f}")
print(f"Std:          {np.std(vals):.4f}")
print(f"Min:          {np.min(vals):.4f}  ({classes[vals.index(np.min(vals))]})")
print(f"Max:          {np.max(vals):.4f}  ({classes[vals.index(np.max(vals))]})")
print(f"Range:        {np.max(vals) - np.min(vals):.4f}")

# 分类讨论
print(f"\n--- Per-Class Analysis ---")
print(f"{'Class':<20} {'AUROC':<10} {'vs Random (0.5)'}")
print("-" * 45)
above_random = []
below_random = []
for cls, v in present.items():
    diff = v - 0.5
    flag = "ABOVE" if diff > 0 else "BELOW"
    print(f"{CLASS_CN[cls]:<20} {v:.4f}     {diff:+.4f} ({flag})")
    if diff > 0:
        above_random.append(cls)
    else:
        below_random.append(cls)

print(f"\nAbove random (0.5): {len(above_random)}/5 — {above_random}")
print(f"Below random (0.5): {len(below_random)}/5 — {below_random}")

# 效应量评估
print(f"\n--- Effect Sizes (vs random baseline 0.50) ---")
for cls, v in sorted(present.items(), key=lambda x: x[1], reverse=True):
    # 粗略效应量（单样本，无 std）
    d = (v - 0.5) / 0.1  # 假设 pooled SD ≈ 0.1
    label = "large" if abs(d) > 0.8 else "medium" if abs(d) > 0.5 else "small"
    print(f"  {CLASS_CN[cls]:<20}: d ≈ {d:+.2f} ({label})")

# ── 图表 ───────────────────────────────────────────────────────────────
if HAS_MPL:
    # 1. 柱状图
    fig, ax = plt.subplots(figsize=(8, 5))
    sorted_data = sorted(present.items(), key=lambda x: x[1], reverse=True)
    labels = [CLASS_CN[k] for k, v in sorted_data]
    heights = [v for k, v in sorted_data]
    colors = ["#2ECC71" if v > 0.5 else "#E74C3C" for v in heights]

    bars = ax.bar(range(len(labels)), heights, color=colors, edgecolor="black", linewidth=0.8)
    ax.axhline(y=0.5, color="gray", linestyle="--", linewidth=1.0, alpha=0.8, label="Random (0.5)")
    ax.axhline(y=np.mean(vals), color="#3498DB", linestyle="-", linewidth=1.2, alpha=0.8,
               label=f"Mean = {np.mean(vals):.4f}")

    for bar, h in zip(bars, heights):
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.02, f"{h:.4f}", ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=11, rotation=15)
    ax.set_ylabel("AUROC", fontsize=12)
    ax.set_title("G1 (Coarse): Frozen CLIP OSR — AUROC by Held-Out Class\n(5/6 LOCO, Healthy crashed)", fontsize=13, fontweight="bold")
    ax.set_ylim(0, 0.85)
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "g1_bar.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG_DIR / "g1_bar.pdf", bbox_inches="tight")
    plt.close()
    print(f"\n  -> {FIG_DIR / 'g1_bar.png'}")

    # 2. 排序对比图
    fig, ax = plt.subplots(figsize=(8, 4))
    y_pos = range(len(labels))
    ax.barh(y_pos, heights, color=colors, edgecolor="black", linewidth=0.8, height=0.6)
    ax.axvline(x=0.5, color="gray", linestyle="--", linewidth=1.0, alpha=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=11)
    ax.set_xlabel("AUROC", fontsize=12)
    ax.set_title("G1 (Coarse): AUROC Ranking", fontsize=13, fontweight="bold")
    ax.set_xlim(0, 0.85)
    ax.invert_yaxis()

    for i, (h, cls) in enumerate(zip(heights, [k for k, v in sorted_data])):
        ax.text(h + 0.01, i, f"{h:.4f}", va="center", fontsize=10, fontweight="bold")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "g1_ranking.png", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  -> {FIG_DIR / 'g1_ranking.png'}")

    # 3. 难度排序表 (LaTeX-ready)
    tex = []
    tex.append(r"\begin{table}[htbp]")
    tex.append(r"\centering")
    tex.append(r"\caption{G1 (Coarse) baseline: AUROC by held-out class (Frozen CLIP ViT-B/32).}")
    tex.append(r"\label{tab:g1_results}")
    tex.append(r"\begin{tabular}{lcc}")
    tex.append(r"\toprule")
    tex.append(r"Held-Out Class & AUROC & vs Random \\")
    tex.append(r"\midrule")
    for cls, v in sorted(present.items(), key=lambda x: x[1], reverse=True):
        diff = v - 0.5
        tex.append(f"{cls.replace('_', ' ')} & {v:.4f} & {diff:+.4f} \\\\")
    tex.append(r"\midrule")
    tex.append(f"\\textbf{{Mean}} & \\textbf{{{np.mean(vals):.4f}}} & \\textbf{{{np.mean(vals)-0.5:+.4f}}} \\\\")
    tex.append(r"\bottomrule")
    tex.append(r"\end{tabular}")
    tex.append(r"\end{table}")

    tex_path = FIG_DIR / "table_g1.tex"
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("\n".join(tex))
    print(f"  -> {tex_path}")

print(f"\n=== G1 Analysis Complete ===")
