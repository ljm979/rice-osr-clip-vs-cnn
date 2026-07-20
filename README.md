# Open-Set Recognition of Rice Leaf Diseases: A CLIP–CNN Benchmark

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

This repository accompanies the manuscript **"Open-Set Recognition of Rice Leaf Diseases: Benchmarking CLIP, CNN, SVM, and DINOv2 under the Leave-One-Class-Out Protocol"** (Li et al., 2026).

## Overview

Open-set recognition (OSR) — identifying known disease classes while rejecting unknown ones — is critical for real-world plant disease diagnosis. We systematically compare four methods on a six-class rice leaf disease dataset:

| Method | Backbone | OSR Strategy |
|--------|----------|--------------|
| **CNN** | ResNet-50 | Feature prototype (class center) |
| **CLIP** | ViT-B/32 | G2 fine-tuned (global + local) |
| **SVM** | Handcrafted features | One-class scoring |
| **DINOv2** | ViT-B/14 | Frozen + linear probe |

All methods are evaluated under **LOCO** (Leave-One-Class-Out) protocol with 5 random seeds.

## Repository Structure

```
├── paper_draft.md              # Manuscript (v9, Nature-polished)
├── references.bib              # BibTeX reference list (28 entries)
├── experiment/
│   ├── *.py                    # Experiment scripts (training, evaluation, baselines)
│   ├── config.py               # Shared configuration
│   ├── osr_metrics.py          # OSR metric implementations
│   ├── plot_figures.py         # Figure generation (Matplotlib, 300 DPI)
│   ├── output/                 # JSON result files (mean ± std across seeds)
│   └── figures/                # Publication-quality figures (PNG, 300 DPI)
└── code_release/               # Standalone release package
    ├── *.py                    # Core experiment code
    ├── results/                # Key result JSON files
    ├── figures/                # Selected figures
    └── requirements.txt        # Python dependencies
```

## Key Results

| Method | Grand Mean AUROC |
|--------|:----------------:|
| CNN (R50+Proto) | 0.904 |
| CLIP (G2 FT) | 0.868 |
| DINOv2 (Frozen) | 0.836 |
| SVM (Handcrafted) | 0.818 |

CLIP achieves the strongest open-set rejection (FPR@TPR95 = 0.084) despite lower closed-set accuracy, while CNN dominates in AUROC via superior class separation. DINOv2 underperforms expectations when frozen, and SVM remains a competitive low-cost baseline.

## Figures

Five publication-quality figures are provided in `experiment/figures/`:

1. **fig1_auroc_comparison.png** — Four-method AUROC grouped bar chart with error bars
2. **fig2_radar_cnn_vs_clip.png** — Five-metric OSR profile radar chart (CNN vs CLIP)
3. **fig3_per_epoch_trajectories.png** — Per-epoch AUROC small multiples across six LOCOs
4. **fig4_difficulty_heatmap.png** — 4×6 AUROC heatmap (methods × disease classes)
5. **fig5_grand_mean_ranking.png** — Horizontal ranking bar chart of grand mean AUROC

## Data Availability

The dataset is **not** redistributed here. It was compiled from two public sources with harmonized class labels (see `config.py` → `CLASS_MERGE_MAP`):

- **Rice Leaf Disease Image Samples** (Sethy et al., 2020), Mendeley Data, https://doi.org/10.17632/fwcj7stb8r.1 — contributes Bacterial Blight, Leaf Blast (labeled "Blast"), Brown Spot, and Tungro.
- A four-class rice-leaf disease dataset (Brown Spot, Leaf Blast, Neck Blast, Healthy), obtained from **Baidu AI Studio**, https://aistudio.baidu.com/datasetdetail/254694 (accessed 2026-06-18) — contributes Neck Blast and Healthy.

The merged dataset comprises **10,030 images across six classes**, split 70/10/20 (train/val/test) with `RANDOM_SEED = 42`.

## Setup

```bash
# Python 3.9+
pip install -r code_release/requirements.txt
```

**Before running anything, edit the paths at the top of `config.py`** to point to your local machine.

## Reproducibility

- All experiments use fixed seeds: 42, 142, 242, 342, 442
- All experiments were run **CPU-only**
- Results are seed-controlled (`random`, `numpy`, `torch.manual_seed`)
- See `code_release/requirements.txt` for the full dependency list

## Citation

If you use this code or data, please cite our paper:

```bibtex
@article{li2026riceosr,
  title     = {Open-Set Recognition of Rice Leaf Diseases: Benchmarking CLIP, CNN, SVM, and DINOv2 under the Leave-One-Class-Out Protocol},
  author    = {Li, Jiaming},
  journal   = {Computers and Electronics in Agriculture},
  year      = {2026},
  note      = {Under review}
}
```

## License

Code is released under the MIT License (see `code_release/LICENSE`). The datasets remain under the licenses of their original providers (Mendeley / Baidu AI Studio).
