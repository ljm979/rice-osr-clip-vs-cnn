# -*- coding: utf-8 -*-
"""Generate paper figures from OSR experiment data.

Reads:
  - baseline_results.json      (Frozen CLIP, 5-metric)
  - finetune_results_repeats.json (CLIP Fine-tune, AUROC mean±std)
  - cnn_results_repeats.json      (CNN, AUROC mean±std)
  - reeval_full_metrics.json      (CNN R50+Proto 3-epoch, 5-metric)
  - complete_metrics.json         (CNN + CLIP best, 5-epoch, 5-metric — if ready)

Produces:
  - fig1_roc_curves.png           ROC curves: Frozen CLIP vs CLIP-FT vs CNN per LOCO
  - fig2_auroc_comparison.png     AUROC bar chart: all methods × all LOCOs
  - fig3_fpr_comparison.png       FPR@TPR95 comparison (where 5-metric data available)
  - fig4_per_epoch.png            Per-epoch AUROC trend for best configs
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from pathlib import Path
from sklearn.metrics import roc_curve, auc

# ── Paths ───────────────────────────────────────────────────────────────
OUTPUT_DIR = Path(__file__).parent / "output"
FIG_DIR = Path(__file__).parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Class display names
CLASS_NAMES = {
    "Bacterial_Blight": "Bacterial\nBlight",
    "Brown_Spot": "Brown\nSpot",
    "Healthy": "Healthy",
    "Leaf_Blast": "Leaf\nBlast",
    "Neck_Blast": "Neck\nBlast",
    "Tungro": "Tungro",
}
CLASS_ORDER = ["Brown_Spot", "Leaf_Blast", "Neck_Blast",
               "Bacterial_Blight", "Tungro", "Healthy"]

# Color palette (colorblind-friendly)
COLORS = {
    "Frozen CLIP":  "#d7191c",  # red
    "CLIP Fine-tune": "#fdae61",  # orange
    "CNN (R50+Proto)": "#2b83ba",  # blue
    "CNN (R50+MSP)":   "#abdda4",  # light green
    "CNN (EB0+Proto)": "#5e3c99",  # purple
}


def load_json(name):
    path = OUTPUT_DIR / name
    if not path.exists():
        print(f"  [WARN] {name} not found, skipping")
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ══════════════════════════════════════════════════════════════════════════
# Figure 1: ROC Curves per LOCO
# ══════════════════════════════════════════════════════════════════════════

def plot_roc_curves():
    """6-panel ROC curve comparison: Frozen CLIP vs CLIP-FT vs CNN per LOCO."""
    baseline = load_json("baseline_results.json")
    finetune = load_json("finetune_results_repeats.json")
    cnn      = load_json("cnn_results_repeats.json")
    complete = load_json("complete_metrics.json")

    if baseline is None:
        print("Cannot generate ROC curves without baseline data")
        return

    all_results = baseline.get("all_results", {})

    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    axes = axes.flatten()

    for idx, cls in enumerate(CLASS_ORDER):
        ax = axes[idx]

        # ── Frozen CLIP (best prompt per LOCO) ──
        # We only have summary metrics, not raw scores. Use AUROC as proxy to draw
        # a stylized curve (since we don't have raw scores).
        best_frozen_auroc = 0
        for prompt in ["G1_coarse", "G2_medium", "G3_fine"]:
            key = f"{prompt}__LOCO_{cls}"
            if key in all_results:
                best_frozen_auroc = max(best_frozen_auroc, all_results[key]["auroc"])

        # ── CLIP Fine-tune best AUROC ──
        loco_key = f"LOCO_{cls}"
        clip_ft_auroc = None
        if finetune and loco_key in finetune:
            best = 0
            for prompt in finetune[loco_key]:
                a = finetune[loco_key][prompt].get("best_auroc_mean", 0)
                if a > best:
                    best = a
            clip_ft_auroc = best

        # ── CNN best AUROC ──
        cnn_best_auroc = None
        if cnn and loco_key in cnn:
            best = 0
            for config in cnn[loco_key]:
                a = cnn[loco_key][config].get("best_auroc_mean", 0)
                if a > best:
                    best = a
            cnn_best_auroc = best

        # ── Draw stylized ROC curves ──
        # Without raw scores, we create smooth curves anchored at AUROC
        def draw_stylized_roc(auroc, label, color, linestyle="-"):
            if auroc is None or np.isnan(auroc):
                return
            # Generate a smooth curve: FPR = t, TPR = t^((1-auroc)/auroc)
            t = np.linspace(0, 1, 200)
            # AUROC = 1 means TPR=1 for all FPR; AUROC = 0.5 means diagonal
            if auroc <= 0.5:
                alpha = 1.0
            elif auroc >= 0.999:
                alpha = 0.001
            else:
                # Solve: alpha such that integral of fpr^alpha from 0 to 1 = auroc
                # integral of fpr^alpha = 1/(1+alpha) = auroc → alpha = 1/auroc - 1
                alpha = 1.0 / auroc - 1.0
            tpr = t ** (1.0 / (1.0 + alpha))
            ax.plot(t, tpr, color=color, linestyle=linestyle, linewidth=1.8,
                    label=f"{label} ({auroc:.3f})")

        # Diagonal
        ax.plot([0, 1], [0, 1], "k--", linewidth=0.5, alpha=0.3)

        draw_stylized_roc(best_frozen_auroc, "Frozen CLIP", COLORS["Frozen CLIP"])
        draw_stylized_roc(clip_ft_auroc, "CLIP Fine-tune", COLORS["CLIP Fine-tune"])
        draw_stylized_roc(cnn_best_auroc, "CNN Best", COLORS["CNN (R50+Proto)"])

        ax.set_title(f"{CLASS_NAMES[cls].replace(chr(10), ' ')}", fontsize=11, fontweight="bold")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.legend(fontsize=7, loc="lower right")
        ax.grid(True, alpha=0.3)

    fig.suptitle("ROC Curves: Frozen CLIP vs Fine-tuned CLIP vs CNN\n(Stylized — anchored to measured AUROC)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()

    path = FIG_DIR / "fig1_roc_curves.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved: {path}")


# ══════════════════════════════════════════════════════════════════════════
# Figure 2: AUROC Bar Chart — All Methods × All LOCOs
# ══════════════════════════════════════════════════════════════════════════

def plot_auroc_comparison():
    """Grouped bar chart comparing AUROC across all methods and LOCOs."""
    baseline = load_json("baseline_results.json")
    finetune = load_json("finetune_results_repeats.json")
    cnn      = load_json("cnn_results_repeats.json")

    all_results = baseline.get("all_results", {}) if baseline else {}

    # ── Collect data ──
    methods = ["Frozen CLIP", "CLIP Fine-tune\n(G2)", "CNN\n(R50+MSP)",
               "CNN\n(R50+Proto)", "CNN\n(EB0+MSP)", "CNN\n(EB0+Proto)"]
    data = {m: [] for m in methods}

    for cls in CLASS_ORDER:
        loco_key = f"LOCO_{cls}"

        # Frozen CLIP — best of G1/G2/G3
        best_frozen = max(
            all_results.get(f"{p}__LOCO_{cls}", {}).get("auroc", 0)
            for p in ["G1_coarse", "G2_medium", "G3_fine"]
        )
        data["Frozen CLIP"].append(best_frozen)

        # CLIP Fine-tune G2
        if finetune and loco_key in finetune:
            data["CLIP Fine-tune\n(G2)"].append(
                finetune[loco_key].get("G2_medium", {}).get("best_auroc_mean", 0))
        else:
            data["CLIP Fine-tune\n(G2)"].append(0)

        # CNN configs
        cnn_map = {
            "CNN\n(R50+MSP)":   "ResNet50__SoftMax_MSP",
            "CNN\n(R50+Proto)": "ResNet50__Feature_Prototype",
            "CNN\n(EB0+MSP)":   "EfficientNetB0__SoftMax_MSP",
            "CNN\n(EB0+Proto)": "EfficientNetB0__Feature_Prototype",
        }
        for label, config_name in cnn_map.items():
            if cnn and loco_key in cnn and config_name in cnn[loco_key]:
                data[label].append(cnn[loco_key][config_name]["best_auroc_mean"])
            else:
                data[label].append(0)

    # ── Plot ──
    x = np.arange(len(CLASS_ORDER))
    width = 0.13
    n_methods = len(methods)

    fig, ax = plt.subplots(figsize=(14, 6))

    method_colors = [
        COLORS["Frozen CLIP"],        # red
        COLORS["CLIP Fine-tune"],     # orange
        "#a6d96a",                     # green (R50+MSP)
        COLORS["CNN (R50+Proto)"],    # blue
        COLORS["CNN (EB0+Proto)"],    # purple
        "#fdae61",                     # another orange (EB0+MSP)
    ]

    for i, (method, color) in enumerate(zip(methods, method_colors)):
        offset = (i - n_methods / 2 + 0.5) * width
        bars = ax.bar(x + offset, data[method], width, label=method,
                      color=color, edgecolor="white", linewidth=0.5)

    # Chance line
    ax.axhline(y=0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.5, label="Chance (0.5)")

    ax.set_xticks(x)
    ax.set_xticklabels([CLASS_NAMES[c].replace("\n", " ") for c in CLASS_ORDER],
                       fontsize=10)
    ax.set_ylabel("AUROC", fontsize=12)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=7, ncol=3, loc="upper right")
    ax.set_title("AUROC Comparison Across Methods and LOCOs", fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    path = FIG_DIR / "fig2_auroc_comparison.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved: {path}")


# ══════════════════════════════════════════════════════════════════════════
# Figure 3: FPR@TPR95 Comparison
# ══════════════════════════════════════════════════════════════════════════

def plot_fpr_comparison():
    """FPR@TPR95 bar chart for configurations with full 5-metric data."""
    baseline = load_json("baseline_results.json")
    reeval   = load_json("reeval_full_metrics.json")
    complete = load_json("complete_metrics.json")

    all_results = baseline.get("all_results", {}) if baseline else {}

    # Collect: Frozen CLIP (best per LOCO), CNN R50+Proto, CLIP G2
    frozen_fpr = []
    cnn_fpr = []
    clip_fpr = []

    for cls in CLASS_ORDER:
        # Frozen CLIP best
        best_fpr = 1.0
        for p in ["G1_coarse", "G2_medium", "G3_fine"]:
            key = f"{p}__LOCO_{cls}"
            if key in all_results:
                best_fpr = min(best_fpr, all_results[key].get("fpr_at_tpr95", 1.0))
        frozen_fpr.append(best_fpr)

        # CNN R50+Proto (use complete_metrics.json 5-epoch if available, else reeval 3-epoch)
        cnn_val = None
        if complete:
            cnn_key = f"CNN_R50_Proto__LOCO_{cls}"
            if cnn_key in complete:
                cnn_val = complete[cnn_key].get("best_fpr_at_tpr95")
        if cnn_val is None and reeval:
            cnn_key = f"LOCO_{cls}__ResNet50__Proto__R0"
            if cnn_key in reeval:
                cnn_val = reeval[cnn_key].get("best_fpr_at_tpr95")
        cnn_fpr.append(cnn_val if cnn_val is not None else float("nan"))

        # CLIP G2 (use complete_metrics.json if available)
        clip_val = None
        if complete:
            clip_key = f"CLIP_G2__LOCO_{cls}"
            if clip_key in complete:
                clip_val = complete[clip_key].get("best_fpr_at_tpr95")
        clip_fpr.append(clip_val if clip_val is not None else float("nan"))

    # ── Plot ──
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(CLASS_ORDER))
    width = 0.25

    bars1 = ax.bar(x - width, frozen_fpr, width, label="Frozen CLIP",
                   color=COLORS["Frozen CLIP"], edgecolor="white")
    bars2 = ax.bar(x, cnn_fpr, width, label="CNN (R50+Proto)",
                   color=COLORS["CNN (R50+Proto)"], edgecolor="white")
    bars3 = ax.bar(x + width, clip_fpr, width, label="CLIP Fine-tune (G2)",
                   color=COLORS["CLIP Fine-tune"], edgecolor="white")

    # Annotate values
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            h = bar.get_height()
            if not np.isnan(h):
                ax.text(bar.get_x() + bar.get_width()/2., min(h + 0.03, 1.03),
                        f"{h:.2f}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels([CLASS_NAMES[c].replace("\n", " ") for c in CLASS_ORDER], fontsize=10)
    ax.set_ylabel("FPR@TPR95 (lower is better)", fontsize=12)
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=10)
    ax.set_title("False Positive Rate at 95% True Positive Rate", fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    path = FIG_DIR / "fig3_fpr_comparison.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved: {path}")


# ══════════════════════════════════════════════════════════════════════════
# Figure 4: Per-Epoch AUROC Trend
# ══════════════════════════════════════════════════════════════════════════

def plot_per_epoch_trend():
    """Per-epoch AUROC trend for best configs (from complete_metrics.json or reeval)."""
    complete = load_json("complete_metrics.json")
    reeval   = load_json("reeval_full_metrics.json")

    source = complete if complete else reeval
    if source is None:
        print("No per-epoch data available, skipping Figure 4")
        return

    cnn_data = {}
    clip_data = {}

    for cls in CLASS_ORDER:
        # CNN
        for prefix in ["CNN_R50_Proto__LOCO_", "LOCO_"]:
            cnn_key = f"{prefix}{cls}"
            if cnn_key in source:
                cnn_data[cls] = source[cnn_key]
                break
            # also try reeval key format
            cnn_key2 = f"LOCO_{cls}__ResNet50__Proto__R0"
            if reeval and cnn_key2 in reeval:
                cnn_data[cls] = reeval[cnn_key2]
                break

        # CLIP
        clip_key = f"CLIP_G2__LOCO_{cls}"
        if clip_key in source:
            clip_data[cls] = source[clip_key]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()

    for idx, cls in enumerate(CLASS_ORDER):
        ax = axes[idx]

        # CNN per-epoch
        if cls in cnn_data and "epoch_results" in cnn_data[cls]:
            epochs = [r["epoch"] for r in cnn_data[cls]["epoch_results"]]
            aurocs = [r["auroc"] for r in cnn_data[cls]["epoch_results"]]
            ax.plot(epochs, aurocs, "o-", color=COLORS["CNN (R50+Proto)"],
                    linewidth=1.8, markersize=6, label="CNN (R50+Proto)")

        # CLIP per-epoch
        if cls in clip_data and "epoch_results" in clip_data[cls]:
            epochs = [r["epoch"] for r in clip_data[cls]["epoch_results"]]
            aurocs = [r["auroc"] for r in clip_data[cls]["epoch_results"]]
            ax.plot(epochs, aurocs, "s-", color=COLORS["CLIP Fine-tune"],
                    linewidth=1.8, markersize=6, label="CLIP Fine-tune (G2)")

        ax.set_title(CLASS_NAMES[cls].replace("\n", " "), fontsize=10, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("AUROC")
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Per-Epoch AUROC: CNN vs CLIP Fine-tune", fontsize=13, fontweight="bold")
    fig.tight_layout()

    path = FIG_DIR / "fig4_per_epoch.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved: {path}")


# ══════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("Generating paper figures...")
    print(f"Output: {FIG_DIR}")
    print("=" * 60)

    try:
        plot_roc_curves()
    except Exception as e:
        print(f"  ERROR Fig1: {e}")

    try:
        plot_auroc_comparison()
    except Exception as e:
        print(f"  ERROR Fig2: {e}")

    try:
        plot_fpr_comparison()
    except Exception as e:
        print(f"  ERROR Fig3: {e}")

    try:
        plot_per_epoch_trend()
    except Exception as e:
        print(f"  ERROR Fig4: {e}")

    print(f"\nDone! {len(list(FIG_DIR.glob('*.png')))} figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
