"""Generate the OSR Evaluation Framework overview diagram (fig0_framework.png)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 9,
    'axes.titlesize': 11,
    'figure.dpi': 200,
})

fig, ax = plt.subplots(1, 1, figsize=(12, 7))
ax.set_xlim(0, 12)
ax.set_ylim(0, 7)
ax.axis('off')

# Color scheme — one per paradigm
C_CNN = '#2166AC'      # blue
C_CLIP = '#4DAF4A'     # green
C_SVM = '#984EA3'      # purple
C_DINO = '#FF7F00'     # orange
C_FRAMEWORK = '#333333'
C_ARROW = '#666666'

def draw_box(ax, x, y, w, h, color, text, fontsize=8, text_color='white', bold=False):
    """Draw a rounded box with text."""
    box = FancyBboxPatch((x - w/2, y - h/2), w, h,
                          boxstyle="round,pad=0.15",
                          facecolor=color, edgecolor='white', linewidth=1.5, alpha=0.92)
    ax.add_patch(box)
    weight = 'bold' if bold else 'normal'
    ax.text(x, y, text, ha='center', va='center', fontsize=fontsize,
            color=text_color, weight=weight)

def draw_arrow(ax, x1, y1, x2, y2, color=C_ARROW, lw=1.2):
    """Draw an arrow."""
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color, lw=lw, connectionstyle='arc3,rad=0'))

# ============================================================
# TOP: Paradigm boxes
# ============================================================
ax.text(6, 6.75, 'Four Paradigms: The OSR Evaluation Framework', ha='center', va='center',
        fontsize=13, weight='bold', color=C_FRAMEWORK)

y_paradigm = 6.0
w_box = 2.4
h_box = 0.9
xs = [1.6, 4.0, 6.4, 8.8, 11.2]

# CNN
draw_box(ax, xs[0], y_paradigm, w_box, h_box, C_CNN,
         'Supervised CNN\nResNet-50 / EfficientNet-B0', fontsize=7.5)
# CLIP
draw_box(ax, xs[1], y_paradigm, w_box, h_box, C_CLIP,
         'Language-Supervised\nCLIP ViT-B/32', fontsize=7.5)
# SVM
draw_box(ax, xs[2], y_paradigm, w_box, h_box, C_SVM,
         'Classical ML\nHandcrafted + SVM', fontsize=7.5)
# DINOv2
draw_box(ax, xs[3], y_paradigm, w_box, h_box, C_DINO,
         'Self-Supervised\nDINOv2 ViT-B/14', fontsize=7.5)

# ============================================================
# MIDDLE: Protocol
# ============================================================
y_proto = 4.8
draw_box(ax, 6, y_proto, 10.5, 0.75, '#E8E8E8',
         'LOCO Protocol: 6 rounds × 5 known classes + 1 unknown  |  5 seeds × 5 epochs  |  174 OSR evaluation runs  |  10,030 images',
         fontsize=7.5, text_color=C_FRAMEWORK)

# Arrows from paradigms down to protocol
for x in xs:
    draw_arrow(ax, x, y_paradigm - h_box/2, 6, y_proto + h_box/2 + 0.05, C_ARROW, 0.8)

# ============================================================
# MIDDLE-LOW: OSR Scoring
# ============================================================
y_scoring = 3.8
scoring_methods = [
    ('MSP\n(Probability)', C_CNN),
    ('Cosine + Softmax\n(Similarity)', C_CLIP),
    ('Decision Values\n(Margin)', C_SVM),
    ('Feature Prototype\n(Distance)', C_DINO),
]
for i, (label, color) in enumerate(scoring_methods):
    draw_box(ax, 1.6 + i * 2.4, y_scoring, 2.0, 0.65, color, label, fontsize=7)

draw_arrow(ax, 6, y_proto - h_box/2, 6, y_scoring + 0.4, C_ARROW, 1.0)

# ============================================================
# LOWER: Metrics
# ============================================================
y_metrics = 2.6
metrics = ['AUROC', 'AUPR', 'FPR@TPR95', 'OSRC@0.5', 'OSRC@0.1']
for i, m in enumerate(metrics):
    draw_box(ax, 1.3 + i * 2.35, y_metrics, 2.0, 0.5, '#555555', m, fontsize=7.5)

draw_arrow(ax, 6, y_scoring - 0.4, 6, y_metrics + 0.35, C_ARROW, 1.0)

# ============================================================
# BOTTOM: Outputs
# ============================================================
y_output = 1.5
outputs = [
    ('Per-Disease\nAUROC Ranking', C_CNN),
    ('Method Selection\nDecision Framework', C_FRAMEWORK),
    ('5-Seed\nSignificance Tests', C_CLIP),
    ('Per-Epoch\nTrajectories', C_DINO),
]
for i, (label, color) in enumerate(outputs):
    draw_box(ax, 1.6 + i * 2.4, y_output, 2.0, 0.65, color, label, fontsize=7)

draw_arrow(ax, 6, y_metrics - 0.35, 6, y_output + 0.4, C_ARROW, 1.0)

# ============================================================
# LEGEND (right side)
# ============================================================
y_leg = 5.2
legend_items = [
    (C_CNN, 'CNN: ResNet-50 + Feature Prototype (AUROC = 0.900)'),
    (C_CLIP, 'CLIP: ViT-B/32 G2 Fine-tuned (AUROC = 0.873)'),
    (C_SVM, 'SVM: RBF + Handcrafted Features (AUROC = 0.806)'),
    (C_DINO, 'DINOv2: ViT-B/14 Frozen + Probe (AUROC = 0.778)'),
]
ax.text(10.6, 6.3, 'Grand Mean\nRanking', ha='center', fontsize=8, weight='bold', color=C_FRAMEWORK)
for i, (color, label) in enumerate(legend_items):
    yi = y_leg - i * 0.38
    ax.add_patch(plt.Rectangle((9.6, yi - 0.1), 0.35, 0.2, facecolor=color, edgecolor='white', linewidth=0.8))
    ax.text(10.1, yi, label, fontsize=6.2, va='center', color='#444444')

# BOTTOM annotation
ax.text(6, 0.4,
        'Five-metric × Five-seed × Six-LOCO Agricultural OSR Evaluation Framework',
        ha='center', fontsize=9, weight='bold', color=C_FRAMEWORK, style='italic')

plt.tight_layout(pad=0.5)
plt.savefig('D:/水稻数据集/文章/experiment/figures/fig0_framework.png', dpi=200,
            bbox_inches='tight', facecolor='white', edgecolor='none')
plt.close()
print('fig0_framework.png generated.')
