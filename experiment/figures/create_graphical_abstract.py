"""
Graphical Abstract for CEA submission:
"Open-Set Recognition of Rice Leaf Diseases:
 An Evaluation Framework Spanning Vision-Language, Convolutional,
 Self-Supervised, and Classical Paradigms"

Design: 3-panel horizontal layout showing Method × Scenario interaction.
Elsevier specs: ≥300 dpi, ≥531×1328 px (H×W), PDF/TIFF/EPS.
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np

# ── Global style ──────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans', 'Helvetica'],
    'font.size': 9,
    'axes.titlesize': 11,
    'axes.labelsize': 8.5,
    'xtick.labelsize': 7.5,
    'ytick.labelsize': 8,
    'legend.fontsize': 7.5,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
})

# ── Data ──────────────────────────────────────────────────────────────────────
methods = ['CNN\nR50+Proto', 'CLIP\nFine-tuned', 'SVM\nHandcrafted', 'DINOv2\nFrozen']
colors = {'CNN': '#2196F3', 'CLIP': '#4CAF50', 'SVM': '#FF9800', 'DINOv2': '#9C27B0'}
method_keys = ['CNN', 'CLIP', 'SVM', 'DINOv2']

# (same-domain, cross-dataset, near-distance) per method
data = {
    'CNN':    [0.900, 0.742, 0.702],
    'CLIP':   [0.873, 0.583, 0.845],
    'SVM':    [0.806, 0.751, 0.969],
    'DINOv2': [0.778, 0.824, 0.835],
}

tier_names = ['Same-Domain\nLOCO', 'Cross-Dataset\nGeneralisation', 'Near-Distance\nUnknown Rejection']
winners = ['CNN', 'DINOv2', 'SVM']  # best method per tier
best_values = [0.900, 0.824, 0.969]

# ── Create figure ─────────────────────────────────────────────────────────────
# ~15 × 6.5 cm → ~7.1 × 3.1 inches at 300 dpi → ~2126 × 925 px
fig_width = 7.2   # inches
fig_height = 3.0  # inches
fig = plt.figure(figsize=(fig_width, fig_height), facecolor='white')

# ── Grid layout: 3 columns (panels) + small gaps ──────────────────────────────
gs = fig.add_gridspec(1, 3, left=0.06, right=0.97, top=0.78, bottom=0.18,
                       wspace=0.18)

# ── Helper: draw rounded panel background ─────────────────────────────────────
def draw_panel_bg(ax, color='#F5F5F5'):
    """Light background behind each panel."""
    pass  # keep clean white for now

# ── Draw each panel ───────────────────────────────────────────────────────────
bar_height = 0.55
y_positions = np.arange(len(methods))  # 0, 1, 2, 3 → CNN, CLIP, SVM, DINOv2

for col_idx in range(3):
    ax = fig.add_subplot(gs[0, col_idx])

    # Get values for this tier, sorted for ranking (descending)
    tier_values = [data[mk][col_idx] for mk in method_keys]
    winner = winners[col_idx]

    # Sort indices by value descending for bar order
    sorted_idx = np.argsort(tier_values)  # ascending
    sorted_methods = [method_keys[i] for i in sorted_idx]
    sorted_values = [tier_values[i] for i in sorted_idx]
    sorted_colors = [colors[m] for m in sorted_methods]
    sorted_labels = [methods[method_keys.index(m)] for m in sorted_methods]

    # Draw horizontal bars
    for i, (val, col, lbl) in enumerate(zip(sorted_values, sorted_colors, sorted_labels)):
        is_winner = sorted_methods[i] == winner
        edge_color = '#333333' if is_winner else 'none'
        edge_width = 2.0 if is_winner else 0
        alpha = 1.0 if is_winner else 0.65

        bar = ax.barh(i, val, height=bar_height, color=col,
                      edgecolor=edge_color, linewidth=edge_width,
                      alpha=alpha, zorder=3)

        # Value label inside/next to bar
        label_x = val + 0.015
        ax.text(label_x, i, f'{val:.3f}', va='center', fontsize=7.5,
                fontweight='bold' if is_winner else 'normal',
                color='#222222')

        # Winner badge (filled circle)
        if is_winner:
            ax.plot(val + 0.095, i, 'o', color='#D4A017', markersize=8,
                    markeredgecolor='#B8860B', markeredgewidth=1.2,
                    zorder=5, clip_on=False)

    # Y-axis: method names
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(sorted_labels, fontsize=8)
    ax.tick_params(axis='y', pad=2)

    # X-axis
    ax.set_xlim(0.45, 1.10)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xticklabels(['0.5', '0.6', '0.7', '0.8', '0.9', '1.0'], fontsize=7)
    ax.tick_params(axis='x', pad=1)
    ax.set_xlabel('AUROC', fontsize=8, labelpad=2)

    # Chance baseline
    ax.axvline(x=0.5, color='#999999', linewidth=0.8, linestyle='--', zorder=1)

    # Title
    ax.set_title(tier_names[col_idx], fontsize=10, fontweight='bold',
                 color='#222222', pad=6)

    # Subtle grid
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, alpha=0.25, linewidth=0.4, color='#CCCCCC')

    # Remove spines
    for spine in ['top', 'right', 'left']:
        ax.spines[spine].set_visible(False)
    ax.spines['bottom'].set_color('#AAAAAA')
    ax.spines['bottom'].set_linewidth(0.6)

# ── Top title ─────────────────────────────────────────────────────────────────
fig.text(0.5, 0.93,
         'Open-Set Recognition of Rice Leaf Diseases: Method × Scenario Interaction',
         ha='center', va='center', fontsize=11.5, fontweight='bold',
         color='#111111')

fig.text(0.5, 0.86,
         'Four Paradigms (CNN · CLIP · SVM · DINOv2)  ×  Three Evaluation Tiers',
         ha='center', va='center', fontsize=8.5, fontweight='normal',
         color='#555555')

# ── Bottom insight ────────────────────────────────────────────────────────────
fig.text(0.5, 0.08,
         'No single method is universally optimal — the best OSR paradigm depends on the deployment scenario',
         ha='center', va='center', fontsize=9, fontweight='bold',
         color='#333333',
         bbox=dict(boxstyle='round,pad=0.5', facecolor='#FFF9E6',
                   edgecolor='#E6C300', linewidth=1.2))

# ── Arrow annotations between panels ──────────────────────────────────────────
# Small arrows showing ranking reversal
arrow_y = 0.125
fig.text(0.31, arrow_y, 'ranking\nreverses →', ha='center', va='center',
         fontsize=6, color='#888888', style='italic')
fig.text(0.65, arrow_y, 'ranking\nreverses →', ha='center', va='center',
         fontsize=6, color='#888888', style='italic')

# ── Legend (inside top-right area, compact) ───────────────────────────────────
legend_x = 0.78
legend_y_start = 0.88
legend_colors = [colors[k] for k in method_keys]
legend_labels = ['CNN R50+Proto', 'CLIP Fine-tuned', 'SVM Handcrafted', 'DINOv2 Frozen']

for i, (col, lbl) in enumerate(zip(legend_colors, legend_labels)):
    y = legend_y_start - i * 0.06
    fig.text(legend_x, y, '■', ha='left', va='center', fontsize=10,
             color=col, fontweight='bold')
    fig.text(legend_x + 0.03, y, lbl, ha='left', va='center', fontsize=7,
             color='#444444')

# ── Save ──────────────────────────────────────────────────────────────────────
out_dir = r'D:\水稻数据集\文章\experiment\figures'
fig.savefig(f'{out_dir}/graphical_abstract.png', dpi=300, facecolor='white',
            edgecolor='none')
fig.savefig(f'{out_dir}/graphical_abstract.pdf', dpi=300, facecolor='white',
            edgecolor='none')
fig.savefig(f'{out_dir}/graphical_abstract.tiff', dpi=300, facecolor='white',
            edgecolor='none', pil_kwargs={'compression': 'tiff_lzw'})

print(f'Graphical abstract saved to {out_dir}/graphical_abstract.[png, pdf, tiff]')
print(f'Dimensions: {int(fig_width*300)}×{int(fig_height*300)} px @ 300 dpi')
plt.close()
