# -*- coding: utf-8 -*-
"""基线实验分析与可视化"""
import json, os, sys
import numpy as np
from pathlib import Path
from scipy import stats
from collections import defaultdict

# 尝试导入绘图库
try:
    import matplotlib
    matplotlib.use("Agg")  # 无 GUI 后端
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    print("[WARN] matplotlib not available, skipping plots")

OUTPUT_DIR = Path(__file__).parent / "output"
FIG_DIR = OUTPUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ── 配色 ──────────────────────────────────────────────────────────────
COLORS = {"G1_coarse": "#E8A87C", "G2_medium": "#95E1D3", "G3_fine": "#F38181"}
G_LABELS = {"G1_coarse": "G1 (Coarse)", "G2_medium": "G2 (Medium)", "G3_fine": "G3 (Fine)"}


def load_results(path=None):
    """加载基线结果"""
    if path is None:
        path = OUTPUT_DIR / "baseline_results.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_dataframe(data):
    """将嵌套结果展平为 DataFrame 结构"""
    rows = []
    for key, metrics in data["all_results"].items():
        # key = "G1_coarse__LOCO_Brown_Spot"
        parts = key.split("__")
        prompt = parts[0]
        loco = parts[1].replace("LOCO_", "")
        row = {
            "prompt": prompt,
            "loco": loco,
            "auroc": metrics.get("auroc", np.nan),
            "auroc_std": metrics.get("auroc_std", np.nan),
            "aupr": metrics.get("aupr", np.nan),
            "fpr_at_tpr95": metrics.get("fpr_at_tpr95", np.nan),
            "osrc_at_05": metrics.get("osrc_at_05", np.nan),
            "osrc_at_10": metrics.get("osrc_at_10", np.nan),
        }
        rows.append(row)
    return rows


def print_summary_table(rows):
    """打印详细汇总表"""
    print("\n" + "=" * 90)
    print("Full Results: 3 Prompts x 6 LOCO")
    print("=" * 90)
    loco_order = ["Brown_Spot", "Leaf_Blast", "Neck_Blast", "Bacterial_Blight", "Tungro", "Healthy"]
    prompt_order = ["G1_coarse", "G2_medium", "G3_fine"]

    # 表头
    header = f"{'LOCO':<20}"
    for p in prompt_order:
        header += f" | {G_LABELS[p]:^25}"
    print(header)
    print("-" * 90)

    for loco in loco_order:
        line = f"{loco:<20}"
        for p in prompt_order:
            row = [r for r in rows if r["prompt"] == p and r["loco"] == loco]
            if row:
                r = row[0]
                line += f" | {r['auroc']:.4f} +/- {r['auroc_std']:.4f}"
            else:
                line += f" | {'N/A':^25}"
        print(line)

    # 均值行
    print("-" * 90)
    line = f"{'MEAN':<20}"
    for p in prompt_order:
        vals = [r["auroc"] for r in rows if r["prompt"] == p and not np.isnan(r["auroc"])]
        if vals:
            line += f" | {np.mean(vals):.4f} +/- {np.std(vals):.4f}"
    print(line)
    print("=" * 90)

    # 按 LOCO 的均值
    print(f"\n{'LOCO':<20} | {'Mean AUROC':^12} | {'SD':^12}")
    print("-" * 50)
    for loco in loco_order:
        vals = [r["auroc"] for r in rows if r["loco"] == loco and not np.isnan(r["auroc"])]
        if vals:
            print(f"{loco:<20} | {np.mean(vals):.4f}      | {np.std(vals):.4f}")


def statistical_analysis(rows):
    """执行统计检验"""
    prompt_order = ["G1_coarse", "G2_medium", "G3_fine"]
    print("\n" + "=" * 70)
    print("Statistical Analysis")
    print("=" * 70)

    # 1. 按提示粒度的描述统计
    print("\n--- Descriptive Statistics by Prompt ---")
    for p in prompt_order:
        vals = [r["auroc"] for r in rows if r["prompt"] == p and not np.isnan(r["auroc"])]
        if len(vals) >= 2:
            print(f"  {G_LABELS[p]}: n={len(vals)}, mean={np.mean(vals):.4f}, "
                  f"sd={np.std(vals):.4f}, se={stats.sem(vals):.4f}, "
                  f"CI95=[{np.mean(vals)-1.96*np.std(vals)/np.sqrt(len(vals)):.4f}, "
                  f"{np.mean(vals)+1.96*np.std(vals)/np.sqrt(len(vals)):.4f}]")

    # 2. 正态性检验 (Shapiro-Wilk)
    print("\n--- Normality (Shapiro-Wilk) ---")
    for p in prompt_order:
        vals = [r["auroc"] for r in rows if r["prompt"] == p and not np.isnan(r["auroc"])]
        if len(vals) >= 3:
            w, pval = stats.shapiro(vals)
            print(f"  {G_LABELS[p]}: W={w:.4f}, p={pval:.4f} {'(Normal)' if pval>0.05 else '(Non-normal)'}")

    # 3. 组间比较 (ANOVA 或 Friedman)
    groups = {}
    for p in prompt_order:
        vals = [r["auroc"] for r in rows if r["prompt"] == p and not np.isnan(r["auroc"])]
        if vals:
            groups[p] = vals

    if len(groups) >= 2:
        # 检查是否所有组都正态
        all_normal = True
        for p, vals in groups.items():
            if len(vals) >= 3:
                _, pval = stats.shapiro(vals)
                if pval < 0.05:
                    all_normal = False

        if all_normal and len(groups) == 3:
            # One-way ANOVA
            f_stat, p_anova = stats.f_oneway(*groups.values())
            print(f"\n--- One-Way ANOVA ---")
            print(f"  F({len(groups)-1}, {sum(len(v)-1 for v in groups.values())}) = {f_stat:.4f}, p = {p_anova:.4f}")

            # Eta-squared
            all_vals = np.concatenate(list(groups.values()))
            grand_mean = np.mean(all_vals)
            ss_between = sum(len(v) * (np.mean(v) - grand_mean)**2 for v in groups.values())
            ss_total = sum((x - grand_mean)**2 for x in all_vals)
            eta_sq = ss_between / ss_total
            print(f"  Eta-squared = {eta_sq:.4f} ({'large' if eta_sq>0.14 else 'medium' if eta_sq>0.06 else 'small'} effect)")
        else:
            # Friedman (non-parametric)
            # 需要配对数据：按 LOCO 配对
            loco_list = list(set(r["loco"] for r in rows))
            group_data = []
            for loco in loco_list:
                row_vals = []
                for p in prompt_order:
                    match = [r for r in rows if r["prompt"] == p and r["loco"] == loco]
                    if match:
                        row_vals.append(match[0]["auroc"])
                if len(row_vals) == len(prompt_order):
                    group_data.append(row_vals)
            if len(group_data) >= 3:
                group_arr = np.array(group_data)
                chi2, p_friedman = stats.friedmanchisquare(*[group_arr[:, i] for i in range(group_arr.shape[1])])
                print(f"\n--- Friedman Test (non-parametric) ---")
                print(f"  Chi2 = {chi2:.4f}, p = {p_friedman:.4f}")
                # Kendall's W
                k = group_arr.shape[1]
                n = group_arr.shape[0]
                W = chi2 / (n * (k - 1))
                print(f"  Kendall's W = {W:.4f}")

    # 4. 配对比较
    print("\n--- Paired t-tests (by LOCO) ---")
    for i, p1 in enumerate(prompt_order):
        for p2 in prompt_order[i+1:]:
            diffs = []
            for loco in set(r["loco"] for r in rows):
                v1 = [r["auroc"] for r in rows if r["prompt"] == p1 and r["loco"] == loco]
                v2 = [r["auroc"] for r in rows if r["prompt"] == p2 and r["loco"] == loco]
                if v1 and v2:
                    diffs.append(v1[0] - v2[0])
            if len(diffs) >= 2:
                t_stat, p_val = stats.ttest_rel(
                    [r["auroc"] for r in rows if r["prompt"] == p1],
                    [r["auroc"] for r in rows if r["prompt"] == p2]
                )
                # Cohen's d
                d_val = np.mean(diffs) / np.std(diffs, ddof=1) if np.std(diffs, ddof=1) > 0 else 0
                sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "n.s."
                print(f"  {G_LABELS[p1]} vs {G_LABELS[p2]}: t={t_stat:.4f}, p={p_val:.4f} {sig}, d={d_val:.4f}")

    # 5. 最佳提示
    means = {p: np.mean(vals) for p, vals in groups.items()}
    best = max(means, key=means.get)
    print(f"\n--- Best Prompt ---")
    print(f"  {G_LABELS[best]}: mean AUROC = {means[best]:.4f}")


def plot_bar_by_prompt(rows):
    """柱状图：按提示粒度的 AUROC"""
    if not HAS_MPL:
        return
    prompt_order = ["G1_coarse", "G2_medium", "G3_fine"]
    means, sds, labels = [], [], []
    for p in prompt_order:
        vals = [r["auroc"] for r in rows if r["prompt"] == p and not np.isnan(r["auroc"])]
        if vals:
            means.append(np.mean(vals))
            sds.append(np.std(vals))
            labels.append(G_LABELS[p])

    fig, ax = plt.subplots(figsize=(6, 4.5))
    x = np.arange(len(labels))
    bars = ax.bar(x, means, yerr=sds, capsize=8, color=[COLORS[p] for p in prompt_order],
                  edgecolor="black", linewidth=0.8, width=0.55)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("AUROC", fontsize=12)
    ax.set_title("OSR Performance by Prompt Granularity (Frozen CLIP)", fontsize=13, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.axhline(y=0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.7, label="Random")
    ax.legend(fontsize=9)

    # 数值标注
    for bar, m, s in zip(bars, means, sds):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + s + 0.02,
                f"{m:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "bar_by_prompt.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG_DIR / "bar_by_prompt.pdf", bbox_inches="tight")
    plt.close()
    print(f"  -> {FIG_DIR / 'bar_by_prompt.png'}")


def plot_bar_by_loco(rows):
    """柱状图：按 LOCO 的 AUROC（分提示）"""
    if not HAS_MPL:
        return
    loco_order = ["Brown_Spot", "Leaf_Blast", "Neck_Blast", "Bacterial_Blight", "Tungro", "Healthy"]
    prompt_order = ["G1_coarse", "G2_medium", "G3_fine"]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(loco_order))
    width = 0.25

    for i, p in enumerate(prompt_order):
        vals = []
        for loco in loco_order:
            match = [r["auroc"] for r in rows if r["prompt"] == p and r["loco"] == loco]
            vals.append(match[0] if match else np.nan)
        bars = ax.bar(x + i * width, vals, width, label=G_LABELS[p],
                      color=COLORS[p], edgecolor="black", linewidth=0.5)

    ax.set_xticks(x + width)
    ax.set_xticklabels([l.replace("_", "\n") for l in loco_order], fontsize=9)
    ax.set_ylabel("AUROC", fontsize=12)
    ax.set_title("OSR AUROC by Held-Out Class", fontsize=13, fontweight="bold")
    ax.axhline(y=0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.legend(fontsize=9)
    ax.set_ylim(0, 1.1)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "bar_by_loco.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG_DIR / "bar_by_loco.pdf", bbox_inches="tight")
    plt.close()
    print(f"  -> {FIG_DIR / 'bar_by_loco.png'}")


def plot_heatmap(rows):
    """热力图：提示 × LOCO"""
    if not HAS_MPL:
        return
    loco_order = ["Brown_Spot", "Leaf_Blast", "Neck_Blast", "Bacterial_Blight", "Tungro", "Healthy"]
    prompt_order = ["G1_coarse", "G2_medium", "G3_fine"]

    mat = np.zeros((len(prompt_order), len(loco_order)))
    for i, p in enumerate(prompt_order):
        for j, loco in enumerate(loco_order):
            match = [r["auroc"] for r in rows if r["prompt"] == p and r["loco"] == loco]
            mat[i, j] = match[0] if match else np.nan

    fig, ax = plt.subplots(figsize=(9, 4))
    im = ax.imshow(mat, cmap="RdYlGn", vmin=0.3, vmax=0.9, aspect="auto")

    for i in range(len(prompt_order)):
        for j in range(len(loco_order)):
            if not np.isnan(mat[i, j]):
                text_color = "white" if mat[i, j] < 0.55 else "black"
                ax.text(j, i, f"{mat[i, j]:.4f}", ha="center", va="center",
                        fontsize=10, fontweight="bold", color=text_color)

    ax.set_xticks(range(len(loco_order)))
    ax.set_xticklabels([l.replace("_", " ") for l in loco_order], rotation=30, ha="right", fontsize=10)
    ax.set_yticks(range(len(prompt_order)))
    ax.set_yticklabels([G_LABELS[p] for p in prompt_order], fontsize=10)
    ax.set_title("AUROC Heatmap: Prompt x Held-Out Class", fontsize=13, fontweight="bold")
    cbar = plt.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label("AUROC", fontsize=10)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "heatmap.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG_DIR / "heatmap.pdf", bbox_inches="tight")
    plt.close()
    print(f"  -> {FIG_DIR / 'heatmap.png'}")


def plot_radar(rows):
    """雷达图：按 LOCO 的多指标"""
    if not HAS_MPL:
        return
    from matplotlib.patches import FancyBboxPatch

    metrics_list = ["auroc", "aupr", "osrc_at_05", "osrc_at_10"]
    metric_labels = ["AUROC", "AUPR", "OSCR@FPR05", "OSCR@FPR10"]
    prompt_order = ["G1_coarse", "G2_medium", "G3_fine"]

    # 计算每个 prompt 在各 LOCO 上的均值
    loco_order = ["Brown_Spot", "Leaf_Blast", "Neck_Blast", "Bacterial_Blight", "Tungro", "Healthy"]

    n_metrics = len(metrics_list)
    angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
    angles += angles[:1]  # 闭合

    fig, axes = plt.subplots(2, 3, subplot_kw=dict(projection="polar"), figsize=(14, 10))
    axes = axes.flatten()

    for idx, loco in enumerate(loco_order):
        ax = axes[idx]
        for p in prompt_order:
            row = [r for r in rows if r["prompt"] == p and r["loco"] == loco]
            if row:
                vals = [row[0][m] for m in metrics_list]
                vals += vals[:1]
                ax.fill(angles, vals, alpha=0.15, color=COLORS[p])
                ax.plot(angles, vals, "o-", linewidth=1.5, color=COLORS[p], label=G_LABELS[p], markersize=4)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metric_labels, fontsize=7)
        ax.set_title(loco.replace("_", " "), fontsize=9, fontweight="bold", pad=15)
        ax.set_ylim(0, 1.0)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Multi-Metric Radar by Held-Out Class", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "radar.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG_DIR / "radar.pdf", bbox_inches="tight")
    plt.close()
    print(f"  -> {FIG_DIR / 'radar.png'}")


def create_tables(rows):
    """生成 LaTeX 表格"""
    loco_order = ["Brown_Spot", "Leaf_Blast", "Neck_Blast", "Bacterial_Blight", "Tungro", "Healthy"]
    prompt_order = ["G1_coarse", "G2_medium", "G3_fine"]

    # Table 1: Full results
    tex1 = []
    tex1.append(r"\begin{table}[htbp]")
    tex1.append(r"\centering")
    tex1.append(r"\caption{OSR performance of frozen CLIP (ViT-B/32) across 3 prompt granularities and 6 LOCO configurations.}")
    tex1.append(r"\label{tab:baseline_full}")
    tex1.append(r"\begin{tabular}{lcccc}")
    tex1.append(r"\toprule")
    tex1.append(r"& \multicolumn{3}{c}{AUROC (Mean $\pm$ SD)} \\")
    tex1.append(r"\cmidrule(lr){2-4}")
    tex1.append(r"Held-out Class & G1 (Coarse) & G2 (Medium) & G3 (Fine) \\")
    tex1.append(r"\midrule")

    for loco in loco_order:
        parts = [loco.replace("_", " ")]
        for p in prompt_order:
            row = [r for r in rows if r["prompt"] == p and r["loco"] == loco]
            if row and not np.isnan(row[0]["auroc"]):
                parts.append(f"{row[0]['auroc']:.4f} $\\pm$ {row[0]['auroc_std']:.4f}")
            else:
                parts.append("---")
        tex1.append(" & ".join(parts) + r" \\")

    tex1.append(r"\midrule")
    mean_parts = [r"\textbf{Mean}"]
    for p in prompt_order:
        vals = [r["auroc"] for r in rows if r["prompt"] == p and not np.isnan(r["auroc"])]
        if vals:
            mean_parts.append(f"\\textbf{{{np.mean(vals):.4f}}} $\\pm$ \\textbf{{{np.std(vals):.4f}}}")
    tex1.append(" & ".join(mean_parts) + r" \\")
    tex1.append(r"\bottomrule")
    tex1.append(r"\end{tabular}")
    tex1.append(r"\end{table}")

    tex_path = FIG_DIR / "table_baseline.tex"
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("\n".join(tex1))
    print(f"  -> {tex_path}")

    # Table 2: Multi-metric summary
    tex2 = []
    tex2.append(r"\begin{table}[htbp]")
    tex2.append(r"\centering")
    tex2.append(r"\caption{Multi-metric comparison across prompt granularities (mean across all LOCO).}")
    tex2.append(r"\label{tab:baseline_metrics}")
    tex2.append(r"\begin{tabular}{lcccc}")
    tex2.append(r"\toprule")
    tex2.append(r"Metric & G1 (Coarse) & G2 (Medium) & G3 (Fine) & $p$-value \\")
    tex2.append(r"\midrule")

    metric_map = [
        ("auroc", "AUROC"),
        ("aupr", "AUPR"),
        ("fpr_at_tpr95", "FPR@TPR95"),
        ("osrc_at_05", "OSCR@FPR=0.05"),
        ("osrc_at_10", "OSCR@FPR=0.10"),
    ]
    for key, label in metric_map:
        parts = [label]
        groups = {}
        for p in prompt_order:
            vals = [r[key] for r in rows if r["prompt"] == p and not np.isnan(r.get(key, np.nan))]
            groups[p] = vals
            parts.append(f"{np.mean(vals):.4f} $\\pm$ {np.std(vals):.4f}")
        if all(len(v) >= 2 for v in groups.values()):
            f_stat, p_val = stats.f_oneway(*groups.values())
            parts.append(f"{p_val:.4f}")
        else:
            parts.append("---")
        tex2.append(" & ".join(parts) + r" \\")

    tex2.append(r"\bottomrule")
    tex2.append(r"\end{tabular}")
    tex2.append(r"\end{table}")

    tex_path2 = FIG_DIR / "table_metrics.tex"
    with open(tex_path2, "w", encoding="utf-8") as f:
        f.write("\n".join(tex2))
    print(f"  -> {tex_path2}")


def main():
    results_path = OUTPUT_DIR / "baseline_results.json"
    if not results_path.exists():
        print(f"ERROR: {results_path} not found. Run baseline first.")
        sys.exit(1)

    print(f"Loading results from {results_path}...")
    data = load_results(results_path)
    rows = build_dataframe(data)

    # 1. 汇总表
    print_summary_table(rows)

    # 2. 统计分析
    statistical_analysis(rows)

    # 3. 可视化
    if HAS_MPL:
        print(f"\nGenerating figures -> {FIG_DIR}/")
        plot_bar_by_prompt(rows)
        plot_bar_by_loco(rows)
        plot_heatmap(rows)
        plot_radar(rows)

    # 4. LaTeX 表格
    print(f"\nGenerating LaTeX tables -> {FIG_DIR}/")
    create_tables(rows)

    print(f"\n=== Analysis Complete ===")


if __name__ == "__main__":
    main()
