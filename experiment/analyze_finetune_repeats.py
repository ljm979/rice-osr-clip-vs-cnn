# -*- coding: utf-8 -*-
"""微调 vs 冻结对比分析 — 3 repeats mean±std 版本"""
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
CLASS_CN = {
    "Brown_Spot": "胡麻叶斑病", "Leaf_Blast": "稻瘟病(叶瘟)", "Neck_Blast": "稻瘟病(穗颈瘟)",
    "Bacterial_Blight": "白叶枯病", "Tungro": "东格鲁病毒病", "Healthy": "健康叶片",
}


def load_baseline():
    path = OUTPUT_DIR / "baseline_results.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def load_finetune_repeats():
    path = OUTPUT_DIR / "finetune_results_repeats.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_comparison(baseline, ft_repeats):
    """Build paired comparison: frozen (single) vs finetune (mean±std) per LOCO x prompt"""
    rows = []
    for loco in LOCO_ORDER:
        ft_entry = ft_repeats.get(f"LOCO_{loco}", {})
        if not ft_entry:
            continue
        for prompt in PROMPT_ORDER:
            frozen_key = f"{prompt}__LOCO_{loco}"
            frozen = baseline["all_results"].get(frozen_key, {})
            frozen_auroc = frozen.get("auroc", np.nan)
            ft = ft_entry.get(prompt, {})
            ft_mean = ft.get("best_auroc_mean", np.nan)
            ft_std = ft.get("best_auroc_std", np.nan)
            ft_aurocs = ft.get("best_aurocs", [])
            delta = ft_mean - frozen_auroc if not np.isnan(frozen_auroc) and not np.isnan(ft_mean) else np.nan
            rows.append({
                "loco": loco,
                "prompt": prompt,
                "frozen_auroc": frozen_auroc,
                "ft_mean": ft_mean,
                "ft_std": ft_std,
                "ft_aurocs": ft_aurocs,
                "delta": delta,
            })
    return rows


def print_comparison_table(rows):
    """完整对比表（mean±std）"""
    print("\n" + "=" * 110)
    print("Phase 4: Frozen vs Fine-tuned CLIP (ViT-B/32, 3 repeats mean±std)")
    print("=" * 110)

    for prompt in PROMPT_ORDER:
        print(f"\n--- {G_LABELS[prompt]} ---")
        print(f"{'LOCO':<20} | {'Frozen':>8} | {'FT mean±std':>16} | {'Δ':>8} | {'Repeats'}")
        print("-" * 75)
        deltas = []
        for loco in LOCO_ORDER:
            r = [x for x in rows if x["prompt"] == prompt and x["loco"] == loco]
            if r:
                r = r[0]
                deltas.append(r["delta"])
                ft_str = f"{r['ft_mean']:.4f}±{r['ft_std']:.4f}"
                auroc_str = ", ".join(f"{v:.4f}" for v in r['ft_aurocs'])
                print(f"{loco:<20} | {r['frozen_auroc']:>8.4f} | {ft_str:>16} | {r['delta']:>+8.4f} | [{auroc_str}]")
        if deltas:
            print("-" * 75)
            print(f"{'MEAN':<20} | {'':>8} | {'':>16} | {np.mean(deltas):>+8.4f} |")
            # Also show mean±std across LOCOs
            print(f"{'MEAN±STD':<20} | {'':>8} | {'':>16} | {np.mean(deltas):>+8.4f}±{np.std(deltas, ddof=1):.4f} |")


def statistical_analysis(rows):
    """统计检验 — 使用 3 repeats 数据"""
    print("\n" + "=" * 80)
    print("Statistical Analysis: Frozen vs Fine-tuned (3 repeats)")
    print("=" * 80)

    # 1. Per-prompt: frozen AUROC vs each FT repeat → one-sample t-test against frozen
    print("\n--- Per-prompt: FT AUROCs vs Frozen baseline ---")
    for prompt in PROMPT_ORDER:
        prompt_rows = [r for r in rows if r["prompt"] == prompt]
        ft_all = []
        frozen_all = []
        for r in prompt_rows:
            ft_all.extend(r["ft_aurocs"])
            frozen_all.extend([r["frozen_auroc"]] * len(r["ft_aurocs"]))
        if len(ft_all) >= 2:
            # Paired by LOCO — use mean per LOCO for paired t-test
            ft_means = [np.mean(r["ft_aurocs"]) for r in prompt_rows]
            frozen_vals = [r["frozen_auroc"] for r in prompt_rows]
            t, p = stats.ttest_rel(ft_means, frozen_vals)
            d = np.mean([f - b for f, b in zip(ft_means, frozen_vals)]) / np.std([f - b for f, b in zip(ft_means, frozen_vals)], ddof=1)
            sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
            print(f"  {G_LABELS[prompt]}: t={t:.4f}, p={p:.4f} {sig}, Cohen's d={d:.4f}")

    # 2. Friedman test (non-parametric) across prompts — more appropriate for N=6 LOCOs
    print("\n--- Friedman Test: FT means across 3 prompts ---")
    groups = {}
    for prompt in PROMPT_ORDER:
        vals = [np.mean(r["ft_aurocs"]) for r in rows if r["prompt"] == prompt]
        if vals:
            groups[prompt] = vals
    if len(groups) == 3:
        # Friedman
        from scipy.stats import friedmanchisquare
        arrays = [np.array(groups[p]) for p in PROMPT_ORDER]
        chi2, p_friedman = friedmanchisquare(*arrays)
        print(f"  Friedman χ²(2) = {chi2:.4f}, p = {p_friedman:.4f} {'(significant)' if p_friedman < 0.05 else '(n.s.)'}")

        # Also regular ANOVA for comparison
        f_stat, p_anova = stats.f_oneway(*arrays)
        all_vals = np.concatenate(arrays)
        grand_mean = np.mean(all_vals)
        ss_between = sum(len(v) * (np.mean(v) - grand_mean)**2 for v in arrays)
        ss_total = sum((x - grand_mean)**2 for x in all_vals)
        eta_sq = ss_between / ss_total if ss_total > 0 else 0
        print(f"  ANOVA F(2, 15) = {f_stat:.4f}, p = {p_anova:.4f}, η² = {eta_sq:.4f}")

    # 3. Show per-LOCO best prompt
    print("\n--- Per-LOCO Best Prompt ---")
    for loco in LOCO_ORDER:
        best_prompt = None
        best_auroc = -1
        for prompt in PROMPT_ORDER:
            r = [x for x in rows if x["prompt"] == prompt and x["loco"] == loco]
            if r and r[0]["ft_mean"] > best_auroc:
                best_auroc = r[0]["ft_mean"]
                best_prompt = prompt
        print(f"  {loco:<20} → {best_prompt} ({best_auroc:.4f})")


def plot_comparison_bars(rows):
    """对比柱状图：冻结 vs 微调（带 error bar）"""
    if not HAS_MPL:
        return

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), sharey=True)

    for pi, prompt in enumerate(PROMPT_ORDER):
        ax = axes[pi]
        subset = [r for r in rows if r["prompt"] == prompt]
        locos_short = [l.replace("_", "\n") for l in LOCO_ORDER]
        frozen = [r["frozen_auroc"] for r in subset]
        ft_mean = [r["ft_mean"] for r in subset]
        ft_std = [r["ft_std"] for r in subset]

        x = np.arange(len(subset))
        width = 0.35
        ax.bar(x - width/2, frozen, width, label="Frozen", color="#B0B0B0",
               edgecolor="black", linewidth=0.5)
        ax.bar(x + width/2, ft_mean, width, yerr=ft_std, capsize=5,
               label="Fine-tuned", color=COLORS[prompt],
               edgecolor="black", linewidth=0.5, error_kw={"linewidth": 1.2})

        # Δ 标注
        for i, (f, tm, d) in enumerate(zip(frozen, ft_mean, [r["delta"] for r in subset])):
            if not np.isnan(f) and not np.isnan(tm):
                y = max(f, tm + (ft_std[i] if not np.isnan(ft_std[i]) else 0)) + 0.05
                ax.annotate(f"Δ={d:+.3f}", (x[i], y), ha="center", fontsize=7.5,
                           fontweight="bold", color="#2E7D32" if d > 0 else "#C62828")

        ax.set_xticks(x)
        ax.set_xticklabels(locos_short, fontsize=8)
        ax.set_title(G_LABELS[prompt], fontsize=12, fontweight="bold")
        ax.axhline(y=0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
        ax.set_ylim(0, 1.20)
        if pi == 0:
            ax.set_ylabel("AUROC", fontsize=11)
            ax.legend(fontsize=9, loc="upper left")

    fig.suptitle("Frozen vs Fine-tuned CLIP: AUROC by LOCO and Prompt (mean±std, n=3)",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "comparison_bars_repeats.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG_DIR / "comparison_bars_repeats.pdf", bbox_inches="tight")
    plt.close()
    print(f"  -> {FIG_DIR / 'comparison_bars_repeats.png'}")


def plot_delta_heatmap(rows):
    """Δ 热力图"""
    if not HAS_MPL:
        return

    mat = np.zeros((len(PROMPT_ORDER), len(LOCO_ORDER)))
    annot = []
    for i, prompt in enumerate(PROMPT_ORDER):
        row_annot = []
        for j, loco in enumerate(LOCO_ORDER):
            r = [x for x in rows if x["prompt"] == prompt and x["loco"] == loco]
            if r:
                mat[i, j] = r[0]["delta"]
                row_annot.append(f"{r[0]['delta']:+.3f}")
            else:
                mat[i, j] = np.nan
                row_annot.append("N/A")
        annot.append(row_annot)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    # Use diverging colormap
    vmax = max(abs(np.nanmax(mat)), abs(np.nanmin(mat))) * 1.1
    im = ax.imshow(mat, cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto")

    for i in range(len(PROMPT_ORDER)):
        for j in range(len(LOCO_ORDER)):
            if not np.isnan(mat[i, j]):
                text_color = "white" if abs(mat[i, j]) > vmax * 0.6 else "black"
                ax.text(j, i, annot[i][j], ha="center", va="center",
                       fontsize=10, fontweight="bold", color=text_color)

    ax.set_xticks(range(len(LOCO_ORDER)))
    ax.set_xticklabels([l.replace("_", " ") for l in LOCO_ORDER], rotation=30, ha="right", fontsize=10)
    ax.set_yticks(range(len(PROMPT_ORDER)))
    ax.set_yticklabels([G_LABELS[p] for p in PROMPT_ORDER], fontsize=10)
    ax.set_title("AUROC Improvement (Δ): Fine-tuned — Frozen\n(mean of 3 repeats)", fontsize=13, fontweight="bold")
    cbar = plt.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label("Δ AUROC", fontsize=10)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "delta_heatmap_repeats.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG_DIR / "delta_heatmap_repeats.pdf", bbox_inches="tight")
    plt.close()
    print(f"  -> {FIG_DIR / 'delta_heatmap_repeats.png'}")


def plot_summary_bars(rows):
    """汇总柱状图：3 prompt 的 frozen vs FT mean±std across LOCOs"""
    if not HAS_MPL:
        return

    fig, ax = plt.subplots(figsize=(8, 5.5))
    x = np.arange(len(PROMPT_ORDER))
    width = 0.32

    frozen_means, frozen_sds = [], []
    ft_means, ft_sds = [], []

    for prompt in PROMPT_ORDER:
        subset = [r for r in rows if r["prompt"] == prompt]
        f_vals = [r["frozen_auroc"] for r in subset]
        frozen_means.append(np.mean(f_vals))
        frozen_sds.append(np.std(f_vals, ddof=1))

        # FT mean across LOCOs — average of per-LOCO means
        ft_m = [np.mean(r["ft_aurocs"]) for r in subset]
        ft_means.append(np.mean(ft_m))
        ft_sds.append(np.std(ft_m, ddof=1))

    bars1 = ax.bar(x - width/2, frozen_means, width, yerr=frozen_sds, capsize=6,
                   label="Frozen (baseline)", color="#B0B0B0", edgecolor="black", linewidth=0.8)
    bars2 = ax.bar(x + width/2, ft_means, width, yerr=ft_sds, capsize=6,
                   label="Fine-tuned (3 repeats)", color="#4ECDC4", edgecolor="black", linewidth=0.8)

    for i, (fm, tm, fsd, tsd) in enumerate(zip(frozen_means, ft_means, frozen_sds, ft_sds)):
        d = tm - fm
        y = max(tm + tsd, fm + fsd) + 0.04
        ax.annotate(f"Δ = +{d:.3f}", (x[i], y), ha="center", fontsize=11,
                   fontweight="bold", color="#2E7D32")

    ax.set_xticks(x)
    ax.set_xticklabels([G_LABELS[p] for p in PROMPT_ORDER], fontsize=11)
    ax.set_ylabel("AUROC (Mean ± SD across LOCOs, n=6)", fontsize=11)
    ax.set_title("OSR Performance: Frozen vs Fine-tuned CLIP\n(ViT-B/32, last 3 layers unfrozen, 3 repeats)",
                 fontsize=13, fontweight="bold")
    ax.axhline(y=0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.legend(fontsize=10, loc="lower right")
    ax.set_ylim(0, 1.15)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "summary_bars_repeats.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG_DIR / "summary_bars_repeats.pdf", bbox_inches="tight")
    plt.close()
    print(f"  -> {FIG_DIR / 'summary_bars_repeats.png'}")


def plot_per_loco_detail(rows):
    """每个 LOCO 的 3 prompt × 3 repeats 详细图"""
    if not HAS_MPL:
        return

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.flatten()

    for li, loco in enumerate(LOCO_ORDER):
        ax = axes[li]
        x = np.arange(len(PROMPT_ORDER))
        width = 0.22

        for ri in range(3):
            offset = (ri - 1) * width
            vals = []
            for prompt in PROMPT_ORDER:
                r = [x for x in rows if x["prompt"] == prompt and x["loco"] == loco]
                if r and len(r[0]["ft_aurocs"]) > ri:
                    vals.append(r[0]["ft_aurocs"][ri])
                else:
                    vals.append(np.nan)
            ax.bar(x + offset, vals, width, label=f"R{ri+1}" if li == 0 else "",
                   color=["#FFB3BA", "#BAFFC9", "#BAE1FF"][ri], edgecolor="black", linewidth=0.4)

        # Frozen baseline line
        frozen_vals = []
        for prompt in PROMPT_ORDER:
            r = [x for x in rows if x["prompt"] == prompt and x["loco"] == loco]
            frozen_vals.append(r[0]["frozen_auroc"] if r else np.nan)
        ax.plot(x, frozen_vals, "D-", color="gray", linewidth=2, markersize=8, label="Frozen" if li == 0 else "")

        ax.set_xticks(x)
        ax.set_xticklabels(["G1", "G2", "G3"], fontsize=9)
        ax.set_title(f"{loco.replace('_',' ')}\n{CLASS_CN.get(loco,'')}", fontsize=10, fontweight="bold")
        ax.set_ylim(0, 1.10)
        ax.axhline(y=0.5, color="gray", linestyle=":", linewidth=0.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", fontsize=9, ncol=4, bbox_to_anchor=(0.98, 0.98))
    fig.suptitle("Per-LOCO Detail: 3 Repeats × 3 Prompts (Fine-tuned) vs Frozen Baseline",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "per_loco_detail_repeats.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG_DIR / "per_loco_detail_repeats.pdf", bbox_inches="tight")
    plt.close()
    print(f"  -> {FIG_DIR / 'per_loco_detail_repeats.png'}")


def create_tex_table(rows):
    """LaTeX 对比表（mean±std 格式）"""
    tex = []
    tex.append(r"\begin{table}[htbp]")
    tex.append(r"\centering")
    tex.append(r"\caption{Frozen vs Fine-tuned CLIP (ViT-B/32) OSR performance. "
               r"Fine-tuned values are mean$\pm$std across 3 independent repeats.}")
    tex.append(r"\label{tab:finetune_repeats}")
    tex.append(r"\begin{tabular}{lcccccc}")
    tex.append(r"\toprule")
    tex.append(r"& \multicolumn{2}{c}{G1 (Coarse)} & \multicolumn{2}{c}{G2 (Medium)} & \multicolumn{2}{c}{G3 (Fine)} \\")
    tex.append(r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7}")
    tex.append(r"Held-out & Frozen & FT (mean$\pm$std) & Frozen & FT (mean$\pm$std) & Frozen & FT (mean$\pm$std) \\")
    tex.append(r"\midrule")

    for loco in LOCO_ORDER:
        parts = [loco.replace("_", " ")]
        for prompt in PROMPT_ORDER:
            r = [x for x in rows if x["prompt"] == prompt and x["loco"] == loco]
            if r:
                r = r[0]
                parts.append(f"{r['frozen_auroc']:.3f} & ${r['ft_mean']:.3f}_{{\\pm{r['ft_std']:.3f}}}$")
            else:
                parts.append("--- & ---")
        tex.append(" & ".join(parts) + r" \\")

    tex.append(r"\midrule")
    # Mean row
    mean_parts = [r"\textbf{Mean}"]
    for prompt in PROMPT_ORDER:
        subset = [x for x in rows if x["prompt"] == prompt]
        f_mean = np.mean([x["frozen_auroc"] for x in subset])
        ft_vals = [x["ft_mean"] for x in subset]
        ft_gmean = np.mean(ft_vals)
        ft_gstd = np.std(ft_vals, ddof=1)
        mean_parts.append(f"\\textbf{{{f_mean:.3f}}} & \\textbf{{${ft_gmean:.3f}_{{\\pm{ft_gstd:.3f}}}$}}")
    tex.append(" & ".join(mean_parts) + r" \\")

    # Delta row
    delta_parts = [r"$\Delta$ (FT $-$ Frozen)"]
    for prompt in PROMPT_ORDER:
        subset = [x for x in rows if x["prompt"] == prompt]
        d_mean = np.mean([x["delta"] for x in subset])
        d_std = np.std([x["delta"] for x in subset], ddof=1)
        delta_parts.append(f"\\multicolumn{{2}}{{c}}{{\\textbf{{+{d_mean:.3f}$\\pm${d_std:.3f}}}}}")
    tex.append(" & ".join(delta_parts) + r" \\")

    tex.append(r"\bottomrule")
    tex.append(r"\end{tabular}")
    tex.append(r"\end{table}")

    tex_path = FIG_DIR / "table_finetune_repeats.tex"
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("\n".join(tex))
    print(f"  -> {tex_path}")


def main():
    print(f"Loading results...")
    baseline = load_baseline()
    ft_repeats = load_finetune_repeats()

    rows = build_comparison(baseline, ft_repeats)
    print(f"Built {len(rows)} comparison rows ({len(LOCO_ORDER)} LOCOs × {len(PROMPT_ORDER)} prompts)")

    # 1. 对比表
    print_comparison_table(rows)

    # 2. 统计分析
    statistical_analysis(rows)

    # 3. 可视化
    if HAS_MPL:
        print(f"\nGenerating figures -> {FIG_DIR}/")
        plot_comparison_bars(rows)
        plot_delta_heatmap(rows)
        plot_summary_bars(rows)
        plot_per_loco_detail(rows)

    # 4. LaTeX
    print(f"\nGenerating LaTeX table -> {FIG_DIR}/")
    create_tex_table(rows)

    print(f"\n=== Analysis Complete ===")


if __name__ == "__main__":
    main()
