# -*- coding: utf-8 -*-
"""微调 vs 冻结对比分析与可视化"""
import json, os, sys
import numpy as np
from pathlib import Path
from scipy import stats

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    print("[WARN] matplotlib not available")

OUTPUT_DIR = Path(__file__).parent / "output"
FIG_DIR = OUTPUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

COLORS = {"G1_coarse": "#E8A87C", "G2_medium": "#95E1D3", "G3_fine": "#F38181"}
G_LABELS = {"G1_coarse": "G1 (Coarse)", "G2_medium": "G2 (Medium)", "G3_fine": "G3 (Fine)"}
PROMPT_ORDER = ["G1_coarse", "G2_medium", "G3_fine"]
LOCO_ORDER = ["Brown_Spot", "Leaf_Blast", "Neck_Blast", "Bacterial_Blight", "Tungro", "Healthy"]


def load_baseline():
    path = OUTPUT_DIR / "baseline_results.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def load_finetune():
    path = OUTPUT_DIR / "finetune_results.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_comparison(baseline, finetune):
    """Build paired comparison rows: frozen vs finetune per LOCO x prompt"""
    rows = []
    for loco in LOCO_ORDER:
        ft_entry = finetune.get(f"LOCO_{loco}", {})
        if ft_entry.get("_skipped"):
            continue
        for prompt in PROMPT_ORDER:
            # Frozen
            frozen_key = f"{prompt}__LOCO_{loco}"
            frozen = baseline["all_results"].get(frozen_key, {})
            frozen_auroc = frozen.get("auroc", np.nan)
            # Finetune
            ft = ft_entry.get(prompt, {})
            ft_auroc = ft.get("best_auroc", np.nan)
            ft_best_epoch = ft.get("best_epoch", np.nan)
            ft_epoch_aurocs = ft.get("epoch_aurocs", [])
            delta = ft_auroc - frozen_auroc if not np.isnan(frozen_auroc) and not np.isnan(ft_auroc) else np.nan
            rows.append({
                "loco": loco,
                "prompt": prompt,
                "frozen_auroc": frozen_auroc,
                "ft_auroc": ft_auroc,
                "delta": delta,
                "ft_best_epoch": ft_best_epoch,
                "ft_epoch_aurocs": ft_epoch_aurocs,
            })
    return rows


def print_comparison_table(rows):
    """完整对比表"""
    print("\n" + "=" * 105)
    print("Phase 4: Frozen vs Fine-tuned CLIP (ViT-B/32, last 3 layers)")
    print("=" * 105)

    for prompt in PROMPT_ORDER:
        print(f"\n--- {G_LABELS[prompt]} ---")
        print(f"{'LOCO':<20} | {'Frozen':>8} | {'FT Best':>8} | {'Δ':>8} | {'Best Ep'}")
        print("-" * 65)
        deltas = []
        for loco in LOCO_ORDER:
            r = [x for x in rows if x["prompt"] == prompt and x["loco"] == loco]
            if r:
                r = r[0]
                deltas.append(r["delta"])
                print(f"{loco:<20} | {r['frozen_auroc']:>8.4f} | {r['ft_auroc']:>8.4f} | {r['delta']:>+8.4f} | E{r['ft_best_epoch']}")
        if deltas:
            print("-" * 65)
            print(f"{'MEAN':<20} | {'':>8} | {'':>8} | {np.mean(deltas):>+8.4f} |")


def print_epoch_analysis(rows):
    """分析 Best Epoch 分布"""
    print("\n" + "=" * 80)
    print("Epoch Selection Analysis")
    print("=" * 80)
    epoch_counts = {}
    for prompt in PROMPT_ORDER:
        epochs = [r["ft_best_epoch"] for r in rows if r["prompt"] == prompt]
        epoch_counts[prompt] = epochs
        print(f"  {G_LABELS[prompt]}: best epochs = {epochs}, "
              f"mean = {np.mean(epochs):.1f}, earliest = {min(epochs)}, latest = {max(epochs)}")

    all_epochs = [r["ft_best_epoch"] for r in rows]
    from collections import Counter
    cnt = Counter(all_epochs)
    print(f"\n  Overall epoch distribution: {dict(sorted(cnt.items()))}")
    print(f"  Select best of all epochs (vs fixed last): "
          f"E5 would be optimal in {cnt.get(5, 0)}/{len(all_epochs)} cases")


def statistical_analysis(rows):
    """统计检验"""
    print("\n" + "=" * 80)
    print("Statistical Analysis: Frozen vs Fine-tuned")
    print("=" * 80)

    # 1. Per-prompt paired t-test
    print("\n--- Paired t-test: Frozen vs FT per prompt ---")
    for prompt in PROMPT_ORDER:
        subset = [r for r in rows if r["prompt"] == prompt]
        frozen_vals = [r["frozen_auroc"] for r in subset]
        ft_vals = [r["ft_auroc"] for r in subset]
        if len(frozen_vals) >= 2:
            t, p = stats.ttest_rel(ft_vals, frozen_vals)
            d = np.mean([f - b for f, b in zip(ft_vals, frozen_vals)]) / np.std([f - b for f, b in zip(ft_vals, frozen_vals)], ddof=1)
            sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
            print(f"  {G_LABELS[prompt]}: t={t:.4f}, p={p:.4f} {sig}, d={d:.4f}")

    # 2. ANOVA across prompts (FT only)
    print("\n--- One-Way ANOVA: FT prompts (after fine-tuning) ---")
    groups = {}
    for prompt in PROMPT_ORDER:
        vals = [r["ft_auroc"] for r in rows if r["prompt"] == prompt]
        if len(vals) >= 2:
            groups[prompt] = vals
    if len(groups) == 3:
        f_stat, p_anova = stats.f_oneway(*groups.values())
        print(f"  F(2, 12) = {f_stat:.4f}, p = {p_anova:.4f} {'(significant)' if p_anova < 0.05 else '(n.s.)'}")
        all_vals = np.concatenate(list(groups.values()))
        grand_mean = np.mean(all_vals)
        ss_between = sum(len(v) * (np.mean(v) - grand_mean)**2 for v in groups.values())
        ss_total = sum((x - grand_mean)**2 for x in all_vals)
        eta_sq = ss_between / ss_total if ss_total > 0 else 0
        print(f"  η² = {eta_sq:.4f} ({'large' if eta_sq > 0.14 else 'medium' if eta_sq > 0.06 else 'small'} effect)")

    # 3. Delta comparison across prompts
    print("\n--- One-Way ANOVA: Δ (FT - Frozen) across prompts ---")
    delta_groups = {}
    for prompt in PROMPT_ORDER:
        vals = [r["delta"] for r in rows if r["prompt"] == prompt and not np.isnan(r["delta"])]
        if len(vals) >= 2:
            delta_groups[prompt] = vals
    if len(delta_groups) == 3:
        f_stat, p_anova = stats.f_oneway(*delta_groups.values())
        print(f"  F(2, 12) = {f_stat:.4f}, p = {p_anova:.4f} {'(significant)' if p_anova < 0.05 else '(n.s.)'}")


def plot_comparison_bars(rows):
    """对比柱状图：冻结 vs 微调"""
    if not HAS_MPL:
        return

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), sharey=True)

    for pi, prompt in enumerate(PROMPT_ORDER):
        ax = axes[pi]
        subset = [r for r in rows if r["prompt"] == prompt]
        locos = [r["loco"] for r in subset]
        frozen = [r["frozen_auroc"] for r in subset]
        ft = [r["ft_auroc"] for r in subset]

        x = np.arange(len(locos))
        width = 0.35
        bars1 = ax.bar(x - width/2, frozen, width, label="Frozen", color="#B0B0B0",
                       edgecolor="black", linewidth=0.5)
        bars2 = ax.bar(x + width/2, ft, width, label="Fine-tuned", color=COLORS[prompt],
                       edgecolor="black", linewidth=0.5)

        # Δ 标注
        for i, (f, t) in enumerate(zip(frozen, ft)):
            if not np.isnan(f) and not np.isnan(t):
                d = t - f
                y = max(f, t) + 0.03
                ax.annotate(f"+{d:.2f}", (x[i], y), ha="center", fontsize=8,
                           fontweight="bold", color="green" if d > 0 else "red")

        ax.set_xticks(x)
        ax.set_xticklabels([l.replace("_", "\n") for l in locos], fontsize=8)
        ax.set_title(G_LABELS[prompt], fontsize=12, fontweight="bold")
        ax.axhline(y=0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
        ax.set_ylim(0, 1.15)
        if pi == 0:
            ax.set_ylabel("AUROC", fontsize=11)
            ax.legend(fontsize=9, loc="upper left")

    fig.suptitle("Frozen vs Fine-tuned CLIP: AUROC by LOCO and Prompt", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "comparison_bars.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG_DIR / "comparison_bars.pdf", bbox_inches="tight")
    plt.close()
    print(f"  -> {FIG_DIR / 'comparison_bars.png'}")


def plot_delta_heatmap(rows):
    """Δ 热力图"""
    if not HAS_MPL:
        return

    mat = np.zeros((len(PROMPT_ORDER), len(LOCO_ORDER)))
    for i, prompt in enumerate(PROMPT_ORDER):
        for j, loco in enumerate(LOCO_ORDER):
            r = [x for x in rows if x["prompt"] == prompt and x["loco"] == loco]
            mat[i, j] = r[0]["delta"] if r else np.nan

    fig, ax = plt.subplots(figsize=(9, 4))
    im = ax.imshow(mat, cmap="RdYlGn", vmin=0.15, vmax=0.55, aspect="auto")

    for i in range(len(PROMPT_ORDER)):
        for j in range(len(LOCO_ORDER)):
            if not np.isnan(mat[i, j]):
                text_color = "white" if mat[i, j] < 0.30 else "black"
                ax.text(j, i, f"+{mat[i, j]:.2f}", ha="center", va="center",
                       fontsize=11, fontweight="bold", color=text_color)

    ax.set_xticks(range(len(LOCO_ORDER)))
    ax.set_xticklabels([l.replace("_", " ") for l in LOCO_ORDER], rotation=30, ha="right", fontsize=10)
    ax.set_yticks(range(len(PROMPT_ORDER)))
    ax.set_yticklabels([G_LABELS[p] for p in PROMPT_ORDER], fontsize=10)
    ax.set_title("AUROC Improvement (Δ): Fine-tuned - Frozen", fontsize=13, fontweight="bold")
    cbar = plt.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label("Δ AUROC", fontsize=10)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "delta_heatmap.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG_DIR / "delta_heatmap.pdf", bbox_inches="tight")
    plt.close()
    print(f"  -> {FIG_DIR / 'delta_heatmap.png'}")


def plot_epoch_curves(rows):
    """每个 LOCO × Prompt 的 epoch-wise AUROC 曲线"""
    if not HAS_MPL:
        return

    fig, axes = plt.subplots(len(LOCO_ORDER), 1, figsize=(12, 14), sharex=True)

    for li, loco in enumerate(LOCO_ORDER):
        ax = axes[li]
        for prompt in PROMPT_ORDER:
            r = [x for x in rows if x["prompt"] == prompt and x["loco"] == loco]
            if r and r[0]["ft_epoch_aurocs"]:
                epoch_vals = r[0]["ft_epoch_aurocs"]
                frozen_val = r[0]["frozen_auroc"]
                epochs = list(range(1, len(epoch_vals) + 1))
                ax.plot(epochs, epoch_vals, "o-", color=COLORS[prompt], linewidth=1.5,
                       markersize=5, label=f"{G_LABELS[prompt]}")
                # Mark best
                best_ep = r[0]["ft_best_epoch"]
                ax.scatter([best_ep], [epoch_vals[best_ep - 1]], s=80, facecolors="none",
                          edgecolors=COLORS[prompt], linewidths=2, zorder=5)
                # Frozen baseline
                ax.axhline(y=frozen_val, color=COLORS[prompt], linestyle=":", linewidth=0.8, alpha=0.6)

        ax.set_ylabel("AUROC", fontsize=9)
        ax.set_title(f"LOCO: {loco}", fontsize=10, fontweight="bold")
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=7, ncol=3, loc="lower right")

    axes[-1].set_xlabel("Epoch", fontsize=11)
    fig.suptitle("Epoch-wise OSR AUROC for Fine-tuned CLIP", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "epoch_curves.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG_DIR / "epoch_curves.pdf", bbox_inches="tight")
    plt.close()
    print(f"  -> {FIG_DIR / 'epoch_curves.png'}")


def plot_summary_bars(rows):
    """汇总柱状图：3 prompt 的 frozen vs FT mean"""
    if not HAS_MPL:
        return

    fig, ax = plt.subplots(figsize=(7, 5))
    x = np.arange(len(PROMPT_ORDER))
    width = 0.30

    frozen_means, ft_means, frozen_sds, ft_sds = [], [], [], []
    for prompt in PROMPT_ORDER:
        subset = [r for r in rows if r["prompt"] == prompt]
        f_vals = [r["frozen_auroc"] for r in subset]
        t_vals = [r["ft_auroc"] for r in subset]
        frozen_means.append(np.mean(f_vals))
        frozen_sds.append(np.std(f_vals))
        ft_means.append(np.mean(t_vals))
        ft_sds.append(np.std(t_vals))

    ax.bar(x - width/2, frozen_means, width, yerr=frozen_sds, capsize=6,
           label="Frozen", color="#B0B0B0", edgecolor="black", linewidth=0.8)
    ax.bar(x + width/2, ft_means, width, yerr=ft_sds, capsize=6,
           label="Fine-tuned", color="#4ECDC4", edgecolor="black", linewidth=0.8)

    for i, (fm, tm) in enumerate(zip(frozen_means, ft_means)):
        d = tm - fm
        ax.annotate(f"Δ = +{d:.3f}", (x[i], tm + ft_sds[i] + 0.04),
                   ha="center", fontsize=10, fontweight="bold", color="#2E7D32")

    ax.set_xticks(x)
    ax.set_xticklabels([G_LABELS[p] for p in PROMPT_ORDER], fontsize=11)
    ax.set_ylabel("AUROC (Mean ± SD)", fontsize=11)
    ax.set_title("OSR Performance: Frozen vs Fine-tuned CLIP", fontsize=13, fontweight="bold")
    ax.axhline(y=0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.legend(fontsize=10)
    ax.set_ylim(0, 1.1)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "summary_bars.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG_DIR / "summary_bars.pdf", bbox_inches="tight")
    plt.close()
    print(f"  -> {FIG_DIR / 'summary_bars.png'}")


def create_tex_table(rows):
    """LaTeX 对比表"""
    tex = []
    tex.append(r"\begin{table}[htbp]")
    tex.append(r"\centering")
    tex.append(r"\caption{Frozen vs Fine-tuned CLIP (ViT-B/32) OSR performance across 3 prompt granularities.}")
    tex.append(r"\label{tab:finetune_comparison}")
    tex.append(r"\begin{tabular}{lcccccc}")
    tex.append(r"\toprule")
    tex.append(r"& \multicolumn{2}{c}{G1 (Coarse)} & \multicolumn{2}{c}{G2 (Medium)} & \multicolumn{2}{c}{G3 (Fine)} \\")
    tex.append(r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7}")
    tex.append(r"Held-out & Frozen & FT (\textsc{E}) & Frozen & FT (\textsc{E}) & Frozen & FT (\textsc{E}) \\")
    tex.append(r"\midrule")

    for loco in LOCO_ORDER:
        parts = [loco.replace("_", " ")]
        for prompt in PROMPT_ORDER:
            r = [x for x in rows if x["prompt"] == prompt and x["loco"] == loco]
            if r:
                r = r[0]
                parts.append(f"{r['frozen_auroc']:.3f} & {r['ft_auroc']:.3f} (E{r['ft_best_epoch']})")
            else:
                parts.append("--- & ---")
        tex.append(" & ".join(parts) + r" \\")

    tex.append(r"\midrule")
    mean_parts = [r"\textbf{Mean}"]
    for prompt in PROMPT_ORDER:
        subset = [x for x in rows if x["prompt"] == prompt]
        f_mean = np.mean([x["frozen_auroc"] for x in subset])
        ft_mean = np.mean([x["ft_auroc"] for x in subset])
        mean_parts.append(f"\\textbf{{{f_mean:.3f}}} & \\textbf{{{ft_mean:.3f}}}")
    tex.append(" & ".join(mean_parts) + r" \\")

    # Δ row
    delta_parts = [r"$\Delta$ (FT $-$ Frozen)"]
    for prompt in PROMPT_ORDER:
        subset = [x for x in rows if x["prompt"] == prompt]
        d_mean = np.mean([x["delta"] for x in subset])
        delta_parts.append(f"\\multicolumn{{2}}{{c}}{{\\textbf{{+{d_mean:.3f}}}}}")
    tex.append(" & ".join(delta_parts) + r" \\")

    tex.append(r"\bottomrule")
    tex.append(r"\end{tabular}")
    tex.append(r"\end{table}")

    tex_path = FIG_DIR / "table_finetune.tex"
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("\n".join(tex))
    print(f"  -> {tex_path}")


def main():
    print(f"Loading results...")
    baseline = load_baseline()
    finetune = load_finetune()

    rows = build_comparison(baseline, finetune)

    # 1. 对比表
    print_comparison_table(rows)

    # 2. Epoch 分析
    print_epoch_analysis(rows)

    # 3. 统计分析
    statistical_analysis(rows)

    # 4. 可视化
    if HAS_MPL:
        print(f"\nGenerating figures -> {FIG_DIR}/")
        plot_comparison_bars(rows)
        plot_delta_heatmap(rows)
        plot_epoch_curves(rows)
        plot_summary_bars(rows)

    # 5. LaTeX
    print(f"\nGenerating LaTeX tables -> {FIG_DIR}/")
    create_tex_table(rows)

    print(f"\n=== Analysis Complete ===")


if __name__ == "__main__":
    main()
