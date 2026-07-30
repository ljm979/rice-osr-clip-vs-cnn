# -*- coding: utf-8 -*-
"""Generate cross-dataset comparison figures for P0 validation."""
import json, os, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

os.environ["PYTHONIOENCODING"] = "utf-8"

OUTPUT_DIR = r"D:\水稻数据集\文章\experiment\figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Load data ──
kaggle = json.load(open(r"D:\水稻数据集\文章\experiment\output\validation_kaggle_extra.json", "r", encoding="utf-8"))
sig = json.load(open(r"D:\水稻数据集\文章\experiment\output\significance_5metric_repeats.json", "r", encoding="utf-8"))
svm = json.load(open(r"D:\水稻数据集\文章\experiment\output\baseline_svm.json", "r", encoding="utf-8"))
dino = json.load(open(r"D:\水稻数据集\文章\experiment\output\baseline_dinov2.json", "r", encoding="utf-8"))

LOCO_ORDER = ["Bacterial_Blight", "Brown_Spot", "Leaf_Blast", "Neck_Blast", "Tungro", "Healthy"]
LOCO_LABELS = ["Bacterial\nBlight", "Brown\nSpot", "Leaf\nBlast", "Neck\nBlast", "Tungro", "Healthy"]
METHODS = ["CNN", "CLIP", "SVM", "DINOv2"]
METHOD_LABELS = ["CNN (R50+Proto)", "CLIP (G2 Frozen)", "SVM (Handcrafted)", "DINOv2 (Frozen)"]
COLORS = ["#2E86AB", "#A23B72", "#F18F01", "#73AB84"]

# ── Build comparison data ──
# Original per-class AUROC
orig = {}
# CNN & CLIP from significance file
for loco in LOCO_ORDER:
    lt = sig["per_loco_table"][loco]
    orig.setdefault("CNN", {})[loco] = {"mean": lt["cnn"]["auroc"]["mean"], "std": lt["cnn"]["auroc"]["std"]}
    orig.setdefault("CLIP", {})[loco] = {"mean": lt["clip"]["auroc"]["mean"], "std": lt["clip"]["auroc"]["std"]}

# SVM from baseline_svm.json
for loco in LOCO_ORDER:
    orig.setdefault("SVM", {})[loco] = {"mean": svm["per_loco"][loco]["best_auroc"], "std": 0.0}

# DINOv2 from baseline_dinov2.json
for loco in LOCO_ORDER:
    orig.setdefault("DINOv2", {})[loco] = {
        "mean": dino["per_loco"][loco]["auroc"]["mean"],
        "std": dino["per_loco"][loco]["auroc"]["std"]
    }

# Kaggle-extra per-class AUROC
kg = {}
for m in ["CNN (R50+Proto)", "CLIP (G2 Frozen)", "SVM (Handcrafted)", "DINOv2 (Frozen)"]:
    ms = m.split(" (")[0].replace("R50+Proto", "CNN").replace("G2 Frozen", "CLIP").replace("Handcrafted", "SVM").replace("Frozen", "DINOv2")
    for loco in LOCO_ORDER:
        d = kaggle["summary"][m]["per_class"][loco]
        kg.setdefault(ms, {})[loco] = {"mean": d["mean"], "std": d["std"]}

# ── Grand means ──
orig_gm = {m: float(np.mean([orig[m][l]["mean"] for l in LOCO_ORDER])) for m in METHODS}
kg_gm = {
    "CNN": kaggle["summary"]["CNN (R50+Proto)"]["grand_mean_auroc"],
    "CLIP": kaggle["summary"]["CLIP (G2 Frozen)"]["grand_mean_auroc"],
    "SVM": kaggle["summary"]["SVM (Handcrafted)"]["grand_mean_auroc"],
    "DINOv2": kaggle["summary"]["DINOv2 (Frozen)"]["grand_mean_auroc"],
}

print("Original Grand Means:", {k: f"{v:.4f}" for k, v in orig_gm.items()})
print("Kaggle-extra Grand Means:", {k: f"{v:.4f}" for k, v in kg_gm.items()})
print("Delta:", {k: f"{kg_gm[k] - orig_gm[k]:+.4f}" for k in METHODS})

# ═══════════════════════════════════════════════════════════
# FIGURE 1: Grouped bar chart — Original vs Kaggle per class
# ═══════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

for mi, (method, ax) in enumerate(zip(METHODS, axes)):
    x = np.arange(len(LOCO_ORDER))
    w = 0.35

    orig_means = [orig[method][l]["mean"] for l in LOCO_ORDER]
    orig_stds = [orig[method][l]["std"] for l in LOCO_ORDER]
    kg_means = [kg[method][l]["mean"] for l in LOCO_ORDER]
    kg_stds = [kg[method][l]["std"] for l in LOCO_ORDER]

    b1 = ax.bar(x - w/2, orig_means, w, yerr=orig_stds, capsize=3,
                color=COLORS[mi], alpha=0.85, edgecolor='white', linewidth=0.5,
                label="Original (same-domain)")
    b2 = ax.bar(x + w/2, kg_means, w, yerr=kg_stds, capsize=3,
                color=COLORS[mi], alpha=0.40, edgecolor=COLORS[mi], linewidth=1.2,
                hatch='///', label="Kaggle-extra (cross-dataset)")

    ax.set_title(METHOD_LABELS[mi], fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(LOCO_LABELS, fontsize=8)
    ax.set_ylabel("AUROC", fontsize=11)
    ax.set_ylim(0.2, 1.05)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.2f'))
    ax.legend(fontsize=8, loc='lower left')
    ax.grid(axis='y', alpha=0.3, linestyle='--')

fig.suptitle("Cross-Dataset Validation: Original vs Kaggle-extra AUROC by Method and LOCO Class",
             fontsize=15, fontweight='bold', y=1.01)
plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "fig_cross_dataset_per_class.png"), dpi=200, bbox_inches='tight')
plt.close()
print("[OK] fig_cross_dataset_per_class.png saved")

# ═══════════════════════════════════════════════════════════
# FIGURE 2: Grand Mean comparison (Original vs Kaggle-extra)
# ═══════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(8, 5))

x = np.arange(len(METHODS))
w = 0.35

orig_gm_vals = [orig_gm[m] for m in METHODS]
kg_gm_vals = [kg_gm[m] for m in METHODS]

bars1 = ax.bar(x - w/2, orig_gm_vals, w, color='#5DADE2', alpha=0.9, edgecolor='white',
               label="Original Experiment (same-domain)")
bars2 = ax.bar(x + w/2, kg_gm_vals, w, color='#E74C3C', alpha=0.75, edgecolor='#C0392B',
               hatch='///', label="Kaggle-extra (cross-dataset)")

# Annotate values and deltas
for i, (m, o, k) in enumerate(zip(METHODS, orig_gm_vals, kg_gm_vals)):
    ax.text(i - w/2, o + 0.01, f"{o:.3f}", ha='center', fontsize=9, fontweight='bold')
    ax.text(i + w/2, k + 0.01, f"{k:.3f}", ha='center', fontsize=9, fontweight='bold')
    delta = k - o
    color = '#C0392B' if delta < -0.01 else '#27AE60'
    ax.text(i, max(o, k) + 0.06, f"delta={delta:+.3f}", ha='center', fontsize=8, color=color,
            fontstyle='italic')

ax.set_xticks(x)
ax.set_xticklabels(METHOD_LABELS, fontsize=11)
ax.set_ylabel("Grand Mean AUROC", fontsize=12)
ax.set_title("Cross-Dataset Generalization: Grand Mean AUROC Comparison", fontsize=14, fontweight='bold')
ax.legend(fontsize=10, loc='upper right')
ax.set_ylim(0.4, 1.05)
ax.grid(axis='y', alpha=0.3, linestyle='--')

plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "fig_cross_dataset_grand_mean.png"), dpi=200, bbox_inches='tight')
plt.close()
print("[OK] fig_cross_dataset_grand_mean.png saved")

# ═══════════════════════════════════════════════════════════
# FIGURE 3: Generalization gap (Original - Kaggle) per class
# ═══════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(10, 6))

x = np.arange(len(LOCO_ORDER))
n_methods = len(METHODS)
w = 0.2

for mi, method in enumerate(METHODS):
    gaps = [orig[method][l]["mean"] - kg[method][l]["mean"] for l in LOCO_ORDER]
    offset = (mi - (n_methods - 1) / 2) * w
    bars = ax.bar(x + offset, gaps, w, color=COLORS[mi], alpha=0.85, edgecolor='white',
                  label=METHOD_LABELS[mi])
    for bi, (bar, gap) in enumerate(zip(bars, gaps)):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{gap:.2f}", ha='center', fontsize=6.5, rotation=90)

ax.axhline(y=0, color='black', linewidth=0.8)
ax.set_xticks(x)
ax.set_xticklabels(LOCO_LABELS, fontsize=10)
ax.set_ylabel("Generalization Gap (Orig - Kaggle)", fontsize=12)
ax.set_title("AUROC Drop from Original to Cross-Dataset (higher bar = more overfitting)", fontsize=13, fontweight='bold')
ax.legend(fontsize=9)
ax.grid(axis='y', alpha=0.3, linestyle='--')

plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "fig_generalization_gap.png"), dpi=200, bbox_inches='tight')
plt.close()
print("[OK] fig_generalization_gap.png saved")

# ── Save comparison table as JSON ──
comparison = {
    "original": {m: {"per_class": orig[m], "grand_mean": orig_gm[m]} for m in METHODS},
    "kaggle_extra": {m: {"per_class": kg[m], "grand_mean": kg_gm[m]} for m in METHODS},
    "generalization_gap": {m: {"per_class": {l: orig[m][l]["mean"] - kg[m][l]["mean"] for l in LOCO_ORDER},
                                "grand_mean_gap": orig_gm[m] - kg_gm[m]} for m in METHODS},
}
with open(r"D:\水稻数据集\文章\experiment\output\cross_dataset_comparison.json", "w", encoding="utf-8") as f:
    json.dump(comparison, f, indent=2, ensure_ascii=False)
print("[OK] cross_dataset_comparison.json saved")

print("\n=== DONE: P0 figures generated ===")
