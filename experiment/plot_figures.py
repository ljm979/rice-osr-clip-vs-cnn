# -*- coding: utf-8 -*-
"""Generate publication-quality figures for the rice OSR paper.

Output: 300-DPI PNGs in ./figures/
Palette: validated dataviz default (blue, green, magenta, yellow).
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# ── Config ─────────────────────────────────────────────────────────────
OUTPUT_DIR = Path(__file__).parent / "figures"
OUTPUT_DIR.mkdir(exist_ok=True)

PALETTE = {
    "cnn":    "#2a78d6",  # blue
    "clip":   "#008300",  # green
    "svm":    "#e87ba4",  # magenta
    "dinov2": "#eda100",  # yellow
}
METHOD_LABELS = {
    "cnn":    "CNN (R50+Proto)",
    "clip":   "CLIP (G2 FT)",
    "svm":    "SVM (Handcrafted)",
    "dinov2": "DINOv2 (Frozen)",
}
LOCO_ORDER = [
    "Bacterial_Blight", "Brown_Spot", "Healthy",
    "Leaf_Blast", "Neck_Blast", "Tungro",
]
LOCO_SHORT = {
    "Bacterial_Blight": "Bacterial\nBlight",
    "Brown_Spot": "Brown\nSpot",
    "Healthy": "Healthy",
    "Leaf_Blast": "Leaf\nBlast",
    "Neck_Blast": "Neck\nBlast",
    "Tungro": "Tungro",
}
METRIC_KEYS = ["auroc", "aupr", "fpr_at_tpr95", "osrc_at_05", "osrc_at_10"]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 150, "savefig.dpi": 300,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "grid.alpha": 0.3, "grid.linewidth": 0.5,
})


# ── Data ────────────────────────────────────────────────────────────────
def load_data():
    base = Path(__file__).parent / "output"
    sig = json.load(open(base / "significance_5metric_repeats.json", "r", encoding="utf-8"))

    cnn_clip = {}
    for method_key, src_key in [("cnn", "cnn"), ("clip", "clip")]:
        cnn_clip[method_key] = {}
        for loco in LOCO_ORDER:
            e = sig["per_loco_table"][loco][src_key]
            cnn_clip[method_key][loco] = {
                m: {"mean": e[m]["mean"], "std": e[m]["std"]} for m in METRIC_KEYS
            }

    svm_raw = json.load(open(base / "baseline_svm.json", "r", encoding="utf-8"))
    svm = {}
    for loco in LOCO_ORDER:
        e = svm_raw["per_loco"][loco]
        svm[loco] = {m: {"mean": e[f"best_{m}"], "std": 0.0} for m in METRIC_KEYS}
    svm_grand = {m: {"mean": svm_raw["grand_mean"][m], "std": 0.0} for m in METRIC_KEYS}

    dino_raw = json.load(open(base / "baseline_dinov2.json", "r", encoding="utf-8"))
    dino = {}
    for loco in LOCO_ORDER:
        e = dino_raw["per_loco"][loco]
        dino[loco] = {m: {"mean": e[m]["mean"], "std": e[m]["std"]} for m in METRIC_KEYS}
    dino_grand = {m: {"mean": dino_raw["grand_mean"][m], "std": 0.0} for m in METRIC_KEYS}

    cnn_grand = {}
    clip_grand = {}
    for m in METRIC_KEYS:
        cnn_grand[m] = {
            "mean": np.mean([cnn_clip["cnn"][l][m]["mean"] for l in LOCO_ORDER]),
            "std": 0.0,
        }
        clip_grand[m] = {
            "mean": np.mean([cnn_clip["clip"][l][m]["mean"] for l in LOCO_ORDER]),
            "std": 0.0,
        }

    all_data = {"cnn": cnn_clip["cnn"], "clip": cnn_clip["clip"], "svm": svm, "dinov2": dino}
    grand_means = {"cnn": cnn_grand, "clip": clip_grand, "svm": svm_grand, "dinov2": dino_grand}
    per_seed = sig.get("per_seed", [])
    return all_data, grand_means, per_seed


# ── Figure 1: AUROC grouped bar chart ──────────────────────────────────
def fig1_auroc_bars(all_data, grand_means):
    methods = ["cnn", "clip", "svm", "dinov2"]
    n_methods = len(methods)
    n_groups = len(LOCO_ORDER) + 1
    x = np.arange(n_groups)
    bar_w = 0.18
    offsets = np.linspace(-1.5 * bar_w, 1.5 * bar_w, n_methods)

    fig, ax = plt.subplots(figsize=(8.5, 4.5))

    for mi, method in enumerate(methods):
        values, errors = [], []
        for loco in LOCO_ORDER:
            v = all_data[method][loco]["auroc"]
            values.append(v["mean"]); errors.append(v["std"])
        gm = grand_means[method]["auroc"]
        values.append(gm["mean"]); errors.append(gm["std"])

        ax.bar(x + offsets[mi], values, bar_w,
               color=PALETTE[method], edgecolor="white", linewidth=0.4,
               yerr=errors, capsize=2.5, error_kw={"linewidth": 0.8, "capthick": 0.8},
               label=METHOD_LABELS[method], zorder=3)
        # Label on Grand Mean bar
        ax.text(x[-1] + offsets[mi], values[-1] + errors[-1] + 0.012,
                f"{values[-1]:.3f}", ha="center", va="bottom", fontsize=6.5,
                color=PALETTE[method], fontweight="bold")

    ax.axhline(y=0.5, color="#898781", linewidth=0.8, linestyle="--", zorder=1)
    ax.text(n_groups - 0.55, 0.508, "Chance (0.5)", fontsize=7, color="#898781", va="bottom")
    ax.set_xticks(x)
    ax.set_xticklabels([LOCO_SHORT[l] for l in LOCO_ORDER] + ["Grand\nMean"], fontsize=7.5)
    ax.set_ylabel("AUROC")
    ax.set_ylim(0.45, 1.04)
    ax.yaxis.set_major_locator(plt.MultipleLocator(0.1))
    ax.grid(axis="y", zorder=0)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, edgecolor="#e1e0d9",
              fontsize=7.5, ncol=2)
    ax.set_title("Figure 1. Four-method AUROC comparison across six rice disease LOCOs",
                 fontweight="bold", pad=10)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig1_auroc_comparison.png", facecolor="white")
    plt.close(fig)
    print("[OK] fig1_auroc_comparison.png")


# ── Figure 2: 5-metric radar (CNN vs CLIP) ─────────────────────────────
def fig2_radar(all_data):
    methods = ["cnn", "clip"]
    metrics_display = ["auroc", "aupr", "fpr_at_tpr95", "osrc_at_05", "osrc_at_10"]
    n_metrics = len(metrics_display)
    values = {}
    for method in methods:
        vals = [np.mean([all_data[method][l][m]["mean"] for l in LOCO_ORDER]) for m in metrics_display]
        values[method] = np.array(vals)

    fpr_idx = metrics_display.index("fpr_at_tpr95")
    for method in methods:
        values[method][fpr_idx] = 1.0 - values[method][fpr_idx]

    angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw={"projection": "polar"})
    metric_names = ["AUROC", "AUPR", "1-FPR@TPR95", "OSRC@0.5", "OSRC@0.1"]

    for method, style in [("cnn", "solid"), ("clip", "dashed")]:
        vals = values[method].tolist() + values[method].tolist()[:1]
        ax.fill(angles, vals, alpha=0.08, color=PALETTE[method])
        ax.plot(angles, vals, linewidth=1.5, markersize=5, color=PALETTE[method],
                marker="o", label=METHOD_LABELS[method], linestyle=style,
                markerfacecolor="white", markeredgewidth=1.2, markeredgecolor=PALETTE[method])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metric_names, fontsize=8.5)
    ax.set_yticklabels([])
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.12), fontsize=8, frameon=False)
    ax.set_title("Figure 2. Five-metric OSR profile: CNN vs CLIP (grand means)",
                 fontweight="bold", pad=20)

    # Annotate values
    for method in methods:
        for i, angle in enumerate(angles[:-1]):
            actual = np.mean([all_data[method][l][metrics_display[i]]["mean"] for l in LOCO_ORDER])
            ax.annotate(f"{actual:.3f}", xy=(angle, values[method][i]),
                       fontsize=6, color=PALETTE[method], ha="center", va="bottom",
                       textcoords="offset points", xytext=(0, 8))

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig2_radar_cnn_vs_clip.png", facecolor="white")
    plt.close(fig)
    print("[OK] fig2_radar_cnn_vs_clip.png")


# ── Figure 3: Per-epoch AUROC trajectories (CNN vs CLIP × 6 LOCOs) ─────
def fig3_per_epoch(per_seed):
    """Small multiples of CNN vs CLIP AUROC over epochs 1-5, from per-seed data."""
    fig, axes = plt.subplots(2, 3, figsize=(9.5, 6.5), sharex=True, sharey=False)
    axes = axes.flatten()
    epochs = [1, 2, 3, 4, 5]

    for i, loco in enumerate(LOCO_ORDER):
        ax = axes[i]
        cnn_epochs = {e: [] for e in epochs}
        clip_epochs = {e: [] for e in epochs}

        for key, entry in per_seed.items():
            if entry.get("unknown_class") != loco:
                continue
            config = entry.get("config", key)
            for er in entry.get("epoch_results", []):
                ep = er.get("epoch")
                auroc = er.get("auroc")
                if ep in epochs and auroc is not None:
                    if "cnn" in config.lower() or "r50" in config.lower() or "resnet" in config.lower():
                        cnn_epochs[ep].append(auroc)
                    elif "clip" in config.lower():
                        clip_epochs[ep].append(auroc)

        if cnn_epochs[1]:
            cnn_mean = [np.mean(cnn_epochs[e]) for e in epochs]
            cnn_std = [np.std(cnn_epochs[e], ddof=1) if len(cnn_epochs[e]) > 1 else 0 for e in epochs]
            ax.errorbar(epochs, cnn_mean, yerr=cnn_std, color=PALETTE["cnn"],
                       marker="o", markersize=4, linewidth=1.2, capsize=2, label="CNN", zorder=3)

        if clip_epochs[1]:
            clip_mean = [np.mean(clip_epochs[e]) for e in epochs]
            clip_std = [np.std(clip_epochs[e], ddof=1) if len(clip_epochs[e]) > 1 else 0 for e in epochs]
            ax.errorbar(epochs, clip_mean, yerr=clip_std, color=PALETTE["clip"],
                       marker="s", markersize=4, linewidth=1.2, capsize=2, label="CLIP", zorder=3)

        ax.set_title(LOCO_SHORT[loco].replace("\n", " "), fontsize=9, fontweight="bold")
        ax.grid(axis="y", zorder=0)
        ax.set_xticks(epochs)
        ax.axhline(y=0.5, color="#898781", linewidth=0.6, linestyle="--", zorder=1)
        if i >= 3: ax.set_xlabel("Epoch", fontsize=8)
        if i in [0, 3]: ax.set_ylabel("AUROC", fontsize=8)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=8,
              frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("Figure 3. Per-epoch AUROC trajectories: CNN vs CLIP across six LOCOs",
                 fontweight="bold", fontsize=11, y=1.01)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig3_per_epoch_trajectories.png", facecolor="white")
    plt.close(fig)
    print("[OK] fig3_per_epoch_trajectories.png")


# ── Figure 4: AUROC heatmap ────────────────────────────────────────────
def fig4_heatmap(all_data):
    methods = ["cnn", "clip", "svm", "dinov2"]
    n_rows, n_cols = len(LOCO_ORDER), len(methods)
    data_matrix = np.zeros((n_rows, n_cols))
    annot_text = []
    for i, loco in enumerate(LOCO_ORDER):
        row_text = []
        for j, method in enumerate(methods):
            val = all_data[method][loco]["auroc"]["mean"]
            std = all_data[method][loco]["auroc"]["std"]
            data_matrix[i, j] = val
            row_text.append(f"{val:.3f}\n{chr(177)}{std:.3f}" if std > 0 else f"{val:.3f}")
        annot_text.append(row_text)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    im = ax.imshow(data_matrix, cmap="YlOrRd", aspect="auto", vmin=0.5, vmax=1.0)
    for i in range(n_rows):
        for j in range(n_cols):
            val = data_matrix[i, j]
            tc = "white" if val < 0.75 else ("black" if val < 0.90 else "white")
            ax.text(j, i, annot_text[i][j], ha="center", va="center",
                   fontsize=7.5, color=tc, fontweight="bold" if val >= 0.90 else "normal")

    ax.set_xticks(range(n_cols))
    ax.set_xticklabels([METHOD_LABELS[m] for m in methods], fontsize=7.5, rotation=15, ha="right")
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels([LOCO_SHORT[l].replace("\n", " ") for l in LOCO_ORDER], fontsize=8)
    cbar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cbar.set_label("AUROC", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    ax.set_title("Figure 4. AUROC heatmap: 4 methods x 6 disease classes",
                 fontweight="bold", pad=10)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig4_difficulty_heatmap.png", facecolor="white")
    plt.close(fig)
    print("[OK] fig4_difficulty_heatmap.png")


# ── Figure 5: Grand mean ranking ───────────────────────────────────────
def fig5_ranking(grand_means):
    methods = ["cnn", "clip", "svm", "dinov2"]
    values = [grand_means[m]["auroc"]["mean"] for m in methods]
    colors = [PALETTE[m] for m in methods]
    labels = [METHOD_LABELS[m] for m in methods]
    y_pos = list(range(len(methods)))[::-1]

    fig, ax = plt.subplots(figsize=(6, 2.2))
    ax.barh(y_pos, values, height=0.55, color=colors, edgecolor="white", linewidth=0.5, zorder=3)

    medals = ["1st", "2nd", "3rd", "4th"]
    for i, (v, label, medal) in enumerate(zip(values, labels, medals)):
        ax.text(v + 0.008, y_pos[i], f"{v:.3f}", va="center", fontsize=10,
               fontweight="bold", color=colors[i])
        ax.text(0.01, y_pos[i], label, va="center", fontsize=9, color="white", fontweight="bold")
        ax.text(v - 0.06, y_pos[i], medal, va="center", fontsize=11, fontweight="bold",
               color="white", ha="center")

    ax.axvline(x=0.5, color="#898781", linewidth=0.8, linestyle="--", zorder=1)
    ax.text(0.505, -0.55, "Chance (0.5)", fontsize=7, color="#898781", va="top")
    ax.set_yticks([]); ax.set_xlim(0, 1.0)
    ax.set_xlabel("Grand Mean AUROC", fontsize=9)
    ax.grid(axis="x", zorder=0)
    ax.set_title("Figure 5. Four-method grand mean AUROC ranking", fontweight="bold", pad=10)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig5_grand_mean_ranking.png", facecolor="white")
    plt.close(fig)
    print("[OK] fig5_grand_mean_ranking.png")


# ── Main ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Loading data...")
    all_data, grand_means, per_seed = load_data()
    print(f"  CNN Grand AUROC:    {grand_means['cnn']['auroc']['mean']:.4f}")
    print(f"  CLIP Grand AUROC:   {grand_means['clip']['auroc']['mean']:.4f}")
    print(f"  SVM Grand AUROC:    {grand_means['svm']['auroc']['mean']:.4f}")
    print(f"  DINOv2 Grand AUROC: {grand_means['dinov2']['auroc']['mean']:.4f}")
    print(f"  Per-seed entries:   {len(per_seed)}")

    print("\nGenerating figures...")
    fig1_auroc_bars(all_data, grand_means)
    fig2_radar(all_data)
    fig3_per_epoch(per_seed)
    fig4_heatmap(all_data)
    fig5_ranking(grand_means)

    print(f"\nDone. All figures saved to {OUTPUT_DIR}")
