# Open-Set Recognition of Rice Leaf Diseases: CLIP vs. CNN

Code and result files accompanying the paper:

> **Open-Set Recognition of Rice Leaf Diseases: A Comparative Study of Vision-Language and Convolutional Architectures.**

This repository provides everything needed to reproduce the open-set recognition (OSR)
experiments comparing a fine-tuned vision-language model (CLIP ViT-B/32) against
convolutional baselines (ResNet-50, EfficientNet-B0) on six rice leaf disease classes,
evaluated under a leave-one-class-out (LOCO) protocol.

---

## Repository structure

```
.
├── config.py                            # Global config: paths, class map, prompts (G1/G2/G3), hyper-params
├── data_prepare.py                      # Dataset assembly, label harmonization, 70/10/20 split (seed 42)
├── clip_adapter.py                      # CLIP (open_clip) load / tokenize helpers
├── osr_metrics.py                       # The 5 OSR metrics (AUROC, AUPR, FPR@TPR95, OSRC@0.5, OSRC@0.1)
├── experiment_baseline.py               # Frozen zero-shot CLIP baseline           (paper §4.1)
├── launcher_finetune_repeats_batch.py   # CLIP fine-tuning, multi-seed             (paper §4.2)
├── cnn_osr_experiment.py                # CNN OSR (MSP & Feature Prototype)         (paper §4.3)
├── complete_metrics.py                  # 5-metric single-run for both winners     (paper §4.3.1, §4.4, App. A)
├── significance_analysis.py             # Paired significance tests on AUROC repeats (paper §4.4, Limitation #8)
├── significance_eval.py                 # >=5-repeat, 5-metric confirmatory experiment (Limitation #8 protocol)
├── plot_figures.py                      # Generates Figures 1-4
├── requirements.txt
├── results/                             # Pre-computed result files cited in the paper
│   ├── baseline_results.json                # Frozen CLIP zero-shot (§4.1)
│   ├── finetune_results_repeats.json        # CLIP main experiment, multi-seed AUROC (§4.2)
│   ├── cnn_results_repeats.json             # CNN main experiment, multi-seed AUROC (§4.3)
│   ├── complete_metrics.json                # 5-metric single-run, both winners (§4.3.1/§4.4/App. A)
│   ├── significance_analysis.json           # Output of significance_analysis.py (§4.4)
│   └── table_cnn_repeats.tex                # LaTeX table of CNN repeats
└── figures/                             # Figures 1-4 (PNG)
```

---

## Data availability

The dataset is **not** redistributed here. It was compiled from two public sources with
harmonized class labels (see `config.py` → `CLASS_MERGE_MAP`):

- **Rice Leaf Disease Image Samples** (Sethy et al., 2020), Mendeley Data,
  https://doi.org/10.17632/fwcj7stb8r.1 — contributes Bacterial Blight, Leaf Blast
  (labeled "Blast"), Brown Spot, and Tungro.
- A four-class rice-leaf disease dataset (Brown Spot, Leaf Blast, Neck Blast,
  Healthy), obtained from **Baidu AI Studio**,
  https://aistudio.baidu.com/datasetdetail/254694 (accessed 2026-06-18)
  — contributes Neck Blast and Healthy.

The merged dataset comprises **10,030 images across six classes**, split 70/10/20
(train/val/test) with `RANDOM_SEED = 42`.

---

## Setup

```bash
# Python 3.9+ (developed on 3.13)
pip install -r requirements.txt
```

**Before running anything, edit the paths at the top of `config.py`** to point to your
local machine (they are currently hard-coded to the authors' environment):

```python
BASE_DIR   = pathlib.Path(r"<path to dataset root>")
DATA_DIR   = BASE_DIR / "..."      # folder containing the two source datasets
OUTPUT_DIR = pathlib.Path(r"<path for results>")
```

---

## Reproducing the results

Run from the repository root after configuring `config.py`:

| Step | Command | Produces | Paper section |
|------|---------|----------|---------------|
| 1. Prepare data | `python data_prepare.py` | train/val/test split | §3.1 |
| 2. Frozen CLIP baseline | `python experiment_baseline.py` | `baseline_results.json` | §4.1 |
| 3. CLIP fine-tuning | `python launcher_finetune_repeats_batch.py` | `finetune_results_repeats.json` | §4.2 |
| 4. CNN OSR | `python cnn_osr_experiment.py` | `cnn_results_repeats.json` | §4.3 |
| 5. 5-metric (winners) | `python complete_metrics.py` | `complete_metrics.json` | §4.3.1, §4.4 |
| 6. Significance (AUROC) | `python significance_analysis.py` | `significance_analysis.json` | §4.4, Lim. #8 |
| 7. Figures | `python plot_figures.py` | `figures/fig1-4.png` | Figures 1-4 |

**Extended confirmatory test.** `significance_eval.py` runs the full 5-metric protocol
with ≥5 repeats per configuration (2 configs × 6 LOCO × 5 seeds), with checkpoint/resume
and paired significance testing on all five metrics:

```bash
python significance_eval.py                 # full run (checkpoint/resume)
python significance_eval.py --analyze-only  # re-run tests on the existing checkpoint
python significance_eval.py --configs cnn --locos Tungro Healthy   # scoped subset
```

Long-running scripts (steps 3–5 and `significance_eval.py`) write per-cell checkpoints,
so they can be interrupted and resumed.

---

## Notes on hardware & determinism

- All experiments were run **CPU-only**; `significance_eval.py` sets
  `torch.set_num_threads(4)`. Results are seed-controlled (`random`, `numpy`,
  `torch.manual_seed`), but small numerical differences across machines/BLAS backends
  are expected.
- CLIP is always **fine-tuned with G2 prompts**; G1/G2/G3 differ only at evaluation time.

---

## Citation

```bibtex
@article{rice_osr_clip_cnn,
  title   = {Open-Set Recognition of Rice Leaf Diseases: A Comparative Study of
             Vision-Language and Convolutional Architectures},
  author  = {李佳名},
  journal = {<Journal>},
  year    = {2026}
}
```

## License

Code is released under the MIT License (see `LICENSE`). The datasets remain under the
licenses of their original providers (Mendeley / Baidu AI Studio).
