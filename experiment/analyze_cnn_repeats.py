# -*- coding: utf-8 -*-
"""Analyze CNN OSR results + CLIP vs CNN comparison"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.font_manager as fm

# Use Microsoft YaHei for CJK labels
_CJK_FONT = None
for _f in fm.fontManager.ttflist:
    if _f.name == "Microsoft YaHei":
        _CJK_FONT = _f
        break
if _CJK_FONT:
    matplotlib.rcParams["font.family"] = _CJK_FONT.name
else:
    # Fallback: try to find any CJK font
    for _f in fm.fontManager.ttflist:
        if any(k in _f.name for k in ["SimHei", "Microsoft YaHei", "Noto Sans CJK"]):
            matplotlib.rcParams["font.family"] = _f.name
            break
matplotlib.rcParams["axes.unicode_minus"] = False
from pathlib import Path
from config import OUTPUT_DIR, KNOWN_CLASSES, CLASS_CN, CNN_BACKBONES, CNN_OSR_METHODS

CNN_CONFIG_ORDER = [
    "ResNet50__SoftMax_MSP", "ResNet50__Feature_Prototype",
    "EfficientNetB0__SoftMax_MSP", "EfficientNetB0__Feature_Prototype",
]
CNN_LABELS = {
    "ResNet50__SoftMax_MSP":       "ResNet-50 + MSP",
    "ResNet50__Feature_Prototype": "ResNet-50 + Prototype",
    "EfficientNetB0__SoftMax_MSP":       "EfficientNet-B0 + MSP",
    "EfficientNetB0__Feature_Prototype": "EfficientNet-B0 + Prototype",
}
LOCO_ORDER = ["Brown_Spot", "Leaf_Blast", "Neck_Blast", "Bacterial_Blight", "Tungro", "Healthy"]

# For CLIP comparison
PROMPT_ORDER = ["G1_coarse", "G2_medium", "G3_fine"]
PROMPT_LABELS = {"G1_coarse": "G1 coarse", "G2_medium": "G2 medium", "G3_fine": "G3 fine"}

OUT = OUTPUT_DIR


def load_json(name):
    p = OUT / name
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


# ═══════════════════════════════════════════════════════════════════════════
# Figure 1: CNN 4 configs × 6 LOCOs bar chart
# ═══════════════════════════════════════════════════════════════════════════

def fig_cnn_comparison(cnn):
    fig, ax = plt.subplots(figsize=(14, 5.5))
    x = np.arange(len(LOCO_ORDER))
    n = len(CNN_CONFIG_ORDER)
    width = 0.8 / n
    colors = ["#2196F3", "#1976D2", "#4CAF50", "#388E3C"]

    for i, config in enumerate(CNN_CONFIG_ORDER):
        means, stds = [], []
        for loco in LOCO_ORDER:
            d = cnn.get(f"LOCO_{loco}", {}).get(config, {})
            means.append(d.get("best_auroc_mean", np.nan))
            stds.append(d.get("best_auroc_std", np.nan))
        offset = (i - (n - 1) / 2) * width
        bars = ax.bar(x + offset, means, width, yerr=stds, capsize=3,
                      color=colors[i], label=CNN_LABELS[config], edgecolor="white", linewidth=0.5)
        for j, (m, s) in enumerate(zip(means, stds)):
            if not np.isnan(m):
                ax.text(x[j] + offset, m + s + 0.008, f"{m:.3f}", ha="center", va="bottom", fontsize=5.5, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels([CLASS_CN.get(l, l) for l in LOCO_ORDER], fontsize=9)
    ax.set_ylabel("AUROC", fontsize=11)
    ax.set_title("CNN OSR: ResNet-50 vs EfficientNet-B0 (MSP & Prototype)", fontsize=12, fontweight="bold")
    ax.legend(fontsize=7.5, ncol=2)
    ax.set_ylim(0.5, 1.05)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "cnn_comparison_bars.png", dpi=200)
    plt.close(fig)
    print("Saved: cnn_comparison_bars.png")


# ═══════════════════════════════════════════════════════════════════════════
# Figure 2: CNN mean across LOCOs (summary)
# ═══════════════════════════════════════════════════════════════════════════

def fig_cnn_summary(cnn):
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#2196F3", "#1976D2", "#4CAF50", "#388E3C"]

    for i, config in enumerate(CNN_CONFIG_ORDER):
        all_aurocs = []
        for loco in LOCO_ORDER:
            d = cnn.get(f"LOCO_{loco}", {}).get(config, {})
            aurocs = d.get("best_aurocs", [])
            all_aurocs.extend([a for a in aurocs if not np.isnan(a)])
        mean = np.mean(all_aurocs) if all_aurocs else np.nan
        std = np.std(all_aurocs, ddof=1) if len(all_aurocs) > 1 else 0
        bar = ax.bar(i, mean, 0.5, yerr=std, capsize=6, color=colors[i],
                     edgecolor="white", linewidth=0.5)
        n_str = f"n={len(all_aurocs)}"
        ax.text(i, mean + std + 0.01, f"{mean:.4f}±{std:.4f}\n({n_str})",
                ha="center", va="bottom", fontsize=9)
        # Scatter individual points
        if all_aurocs:
            ax.scatter(np.full(len(all_aurocs), i) + np.random.uniform(-0.08, 0.08, len(all_aurocs)),
                      all_aurocs, s=15, c="red", alpha=0.5, zorder=5)

    ax.set_xticks(range(len(CNN_CONFIG_ORDER)))
    ax.set_xticklabels([CNN_LABELS[c] for c in CNN_CONFIG_ORDER], fontsize=9)
    ax.set_ylabel("AUROC", fontsize=11)
    ax.set_title("CNN OSR: Mean AUROC across all 6 LOCOs", fontsize=12, fontweight="bold")
    ax.set_ylim(0.5, 1.05)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "cnn_summary_bars.png", dpi=200)
    plt.close(fig)
    print("Saved: cnn_summary_bars.png")


# ═══════════════════════════════════════════════════════════════════════════
# Figure 3: CLIP vs CNN best config comparison
# ═══════════════════════════════════════════════════════════════════════════

def fig_clip_vs_cnn(baseline, ft_clip, cnn):
    """Compare best CLIP config vs best CNN config per LOCO."""
    fig, ax = plt.subplots(figsize=(12, 5.5))

    # Find best CNN config per LOCO (by mean)
    best_cnn_per_loco = {}
    for loco in LOCO_ORDER:
        best_mean = -1
        best_config = None
        for config in CNN_CONFIG_ORDER:
            d = cnn.get(f"LOCO_{loco}", {}).get(config, {})
            m = d.get("best_auroc_mean", -1)
            if m > best_mean:
                best_mean = m
                best_config = config
        if best_config:
            best_cnn_per_loco[loco] = (best_config, cnn.get(f"LOCO_{loco}", {}).get(best_config, {}))

    # Best CLIP prompt per LOCO (from fine-tuned)
    best_clip_per_loco = {}
    for loco in LOCO_ORDER:
        best_mean = -1
        best_prompt = None
        for prompt in PROMPT_ORDER:
            d = ft_clip.get(f"LOCO_{loco}", {}).get(prompt, {})
            m = d.get("best_auroc_mean", -1)
            if m > best_mean:
                best_mean = m
                best_prompt = prompt
        if best_prompt:
            best_clip_per_loco[loco] = (best_prompt, ft_clip.get(f"LOCO_{loco}", {}).get(best_prompt, {}))

    x = np.arange(len(LOCO_ORDER))
    width = 0.3

    for i, (label, color, source) in enumerate([
        ("CNN Best", "#4CAF50", best_cnn_per_loco),
        ("CLIP FT Best", "#FF9800", best_clip_per_loco),
    ]):
        means, stds, names = [], [], []
        for loco in LOCO_ORDER:
            if loco in source:
                cfg, d = source[loco]
                means.append(d.get("best_auroc_mean", np.nan))
                stds.append(d.get("best_auroc_std", np.nan))
                names.append(cfg)
            else:
                means.append(np.nan)
                stds.append(np.nan)
                names.append("-")
        offset = (i - 0.5) * width
        ax.bar(x + offset, means, width, yerr=stds, capsize=3,
               color=color, label=label, edgecolor="white", linewidth=0.5)
        for j, (m, s, cfg) in enumerate(zip(means, stds, names)):
            if not np.isnan(m):
                ax.text(x[j] + offset, m + s + 0.01, f"{m:.3f}", ha="center", va="bottom", fontsize=6.5)
                ax.text(x[j] + offset, 0.52, cfg.replace("__", "\n"), ha="center", va="bottom", fontsize=5, color="gray")

    # Add frozen CLIP baseline
    frozen_means = []
    for loco in LOCO_ORDER:
        best_frozen = -1
        for prompt in PROMPT_ORDER:
            key = f"{prompt}__LOCO_{loco}"
            d = baseline.get("all_results", {}).get(key, {})
            m = d.get("auroc", -1)
            if m > best_frozen:
                best_frozen = m
        frozen_means.append(best_frozen if best_frozen > -1 else np.nan)
    ax.plot(x, frozen_means, "s-", color="#9E9E9E", label="CLIP Frozen Best", markersize=6, linewidth=1.5, zorder=5)

    ax.set_xticks(x)
    ax.set_xticklabels([CLASS_CN.get(l, l) for l in LOCO_ORDER], fontsize=9)
    ax.set_ylabel("AUROC", fontsize=11)
    ax.set_title("Best CNN vs Best CLIP Fine-tuned vs CLIP Frozen", fontsize=12, fontweight="bold")
    ax.legend(fontsize=8)
    ax.set_ylim(0.5, 1.05)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "cnn_vs_clip_bars.png", dpi=200)
    plt.close(fig)
    print("Saved: cnn_vs_clip_bars.png")


# ═══════════════════════════════════════════════════════════════════════════
# Figure 4: Per-LOCO detail with individual repeat scatter
# ═══════════════════════════════════════════════════════════════════════════

def fig_cnn_per_loco(cnn):
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    colors = ["#2196F3", "#1976D2", "#4CAF50", "#388E3C"]

    for ax_idx, loco in enumerate(LOCO_ORDER):
        ax = axes[ax_idx // 3][ax_idx % 3]
        loco_cn = CLASS_CN.get(loco, loco)

        for ci, config in enumerate(CNN_CONFIG_ORDER):
            d = cnn.get(f"LOCO_{loco}", {}).get(config, {})
            aurocs = [a for a in d.get("best_aurocs", []) if not np.isnan(a)]
            if aurocs:
                mean = np.mean(aurocs)
                ax.bar(ci, mean, 0.5, color=colors[ci], alpha=0.8, edgecolor="white")
                x_jitter = np.full(len(aurocs), ci) + np.random.uniform(-0.12, 0.12, len(aurocs))
                ax.scatter(x_jitter, aurocs, s=20, c="red", alpha=0.6, zorder=5)
                ax.text(ci, mean + 0.02, f"{mean:.3f}", ha="center", fontsize=7)

        ax.set_title(loco_cn, fontsize=10, fontweight="bold")
        ax.set_xticks(range(len(CNN_CONFIG_ORDER)))
        ax.set_xticklabels(["R50\nMSP", "R50\nProto", "EB0\nMSP", "EB0\nProto"], fontsize=6.5)
        ax.set_ylim(0.4, 1.05)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("CNN OSR: Per-LOCO Detail (3 repeats × 4 configs)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(OUT / "cnn_per_loco_detail.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved: cnn_per_loco_detail.png")


# ═══════════════════════════════════════════════════════════════════════════
# LaTeX Table
# ═══════════════════════════════════════════════════════════════════════════

def write_latex_table(cnn):
    """Write LaTeX table: rows=LOCOs, columns=CNN config mean±std."""
    lines = []
    lines.append(r"\begin{tabular}{l" + "c" * len(CNN_CONFIG_ORDER) + "}")
    lines.append(r"\toprule")
    lines.append(r"& " + " & ".join(CNN_LABELS[c] for c in CNN_CONFIG_ORDER) + r" \\")
    lines.append(r"\midrule")

    all_config_aurocs = {c: [] for c in CNN_CONFIG_ORDER}
    for loco in LOCO_ORDER:
        row = [CLASS_CN.get(loco, loco)]
        for config in CNN_CONFIG_ORDER:
            d = cnn.get(f"LOCO_{loco}", {}).get(config, {})
            m = d.get("best_auroc_mean", np.nan)
            s = d.get("best_auroc_std", np.nan)
            aurocs = [a for a in d.get("best_aurocs", []) if not np.isnan(a)]
            all_config_aurocs[config].extend(aurocs)
            if not np.isnan(m):
                row.append(f"${m:.4f} \\pm {s:.4f}$")
            else:
                row.append("--")
        lines.append(" & ".join(row) + r" \\")

    # Mean row
    lines.append(r"\midrule")
    mean_row = ["Mean"]
    for config in CNN_CONFIG_ORDER:
        aurocs = all_config_aurocs[config]
        if aurocs:
            mean_row.append(f"${np.mean(aurocs):.4f} \\pm {np.std(aurocs, ddof=1):.4f}$")
        else:
            mean_row.append("--")
    lines.append(" & ".join(mean_row) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")

    tex = "\n".join(lines)
    tex_path = OUT / "table_cnn_repeats.tex"
    tex_path.write_text(tex, encoding="utf-8")
    print(f"Saved: {tex_path.name}")


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("CNN OSR Analysis")
    print("=" * 60)

    cnn = load_json("cnn_results_repeats.json")
    baseline = load_json("baseline_results.json")
    ft_clip = load_json("finetune_results_repeats.json")

    if cnn is None:
        print("ERROR: cnn_results_repeats.json not found. Run cnn_osr_experiment.py first.")
        return

    print(f"\nCNN results: {len(cnn)} LOCOs")
    for loco in sorted(cnn.keys()):
        for config in sorted(cnn[loco].keys()):
            d = cnn[loco][config]
            print(f"  {loco}/{config}: {d['best_auroc_mean']:.4f}±{d['best_auroc_std']:.4f} (n={len(d['best_aurocs'])})")

    fig_cnn_comparison(cnn)
    fig_cnn_summary(cnn)

    if baseline and ft_clip:
        print("\nCLIP comparison data loaded ✓")
        fig_clip_vs_cnn(baseline, ft_clip, cnn)

    fig_cnn_per_loco(cnn)
    write_latex_table(cnn)

    print(f"\n{'='*60}")
    print("Analysis complete! Files in output/:")
    for f in ["cnn_comparison_bars.png", "cnn_summary_bars.png",
              "cnn_vs_clip_bars.png", "cnn_per_loco_detail.png",
              "table_cnn_repeats.tex"]:
        p = OUT / f
        if p.exists():
            print(f"  ✓ {f}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
