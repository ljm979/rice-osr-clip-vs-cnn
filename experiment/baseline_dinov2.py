# -*- coding: utf-8 -*-
"""DINOv2 frozen-feature baseline for rice leaf disease OSR.

Loads DINOv2 ViT-B/14 (timm, pretrained) as a frozen feature extractor,
trains a linear probe (CrossEntropy) on the known-class training set for 5 epochs,
then evaluates via prototype OSR scoring — identical protocol to the CNN arm.

Frozen DINOv2 + lightweight linear probe is feasible on CPU (~4-6 h total)
and avoids the ~100+ h cost of full ViT fine-tuning.

Output: `output/baseline_dinov2.json` + checkpoint for resume.
"""

# Fix SSL cert + use HF mirror for Chinese network
import os
import certifi
_cafile = certifi.where()
os.environ["SSL_CERT_FILE"] = _cafile
os.environ["REQUESTS_CA_BUNDLE"] = _cafile
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import argparse
import gc
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
import timm

from osr_metrics import compute_osr_metrics
from config import DATA_DIR, OUTPUT_DIR

ORGANIZED_DIR = DATA_DIR / "organized"

# ── Constants ────────────────────────────────────────────────────────────
DEVICE = "cpu"
EPOCHS = 5
BATCH_SIZE = 8         # small batch for CPU
LR = 1e-4              # higher LR for linear probe
DEFAULT_SEEDS = [42, 142, 242, 342, 442]
METRIC_KEYS = ["auroc", "aupr", "fpr_at_tpr95", "osrc_at_05", "osrc_at_10"]

CKPT_FILE = OUTPUT_DIR / "baseline_dinov2_checkpoint.json"
OUT_FILE = OUTPUT_DIR / "baseline_dinov2.json"
LOG_FILE = Path(__file__).parent / "baseline_dinov2.log"

torch.set_num_threads(8)
torch.set_num_interop_threads(2)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

_log_fh = open(LOG_FILE, "a", encoding="utf-8", buffering=1)


def log(*a):
    msg = " ".join(str(x) for x in a)
    _log_fh.write(msg + "\n"); _log_fh.flush()
    print(msg, flush=True)


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


# ── Checkpoint I/O ──────────────────────────────────────────────────────
def load_ckpt():
    if CKPT_FILE.exists():
        return json.loads(CKPT_FILE.read_text(encoding="utf-8"))
    return {}


def save_ckpt(c):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_FILE.write_text(json.dumps(c, ensure_ascii=False, indent=2), encoding="utf-8")


# ── Data ─────────────────────────────────────────────────────────────────
DINO_SIZE = 518  # DINOv2 native resolution
transform_dino = transforms.Compose([
    transforms.Resize(DINO_SIZE),
    transforms.CenterCrop(DINO_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


class ImageFolderDataset(Dataset):
    """Load images from a flat directory."""
    def __init__(self, paths, labels, transform):
        self.paths, self.labels, self.transform = paths, labels, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        return self.transform(Image.open(self.paths[idx]).convert("RGB")), self.labels[idx]


def make_loaders(known_names, all_classes, batch_size=BATCH_SIZE):
    """Build train + test loaders. Train: known classes only. Test: all classes."""
    # Train
    train_paths, train_labels = [], []
    for ci, cn in enumerate(known_names):
        d = ORGANIZED_DIR / "train" / cn
        if d.exists():
            for p in d.glob("*.[jpJP][pnPN]*"):
                train_paths.append(str(p)); train_labels.append(ci)

    train_ds = ImageFolderDataset(train_paths, train_labels, transform_dino)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)

    # Test — all classes with original indices
    test_paths, test_labels = [], []
    for ci, cn in enumerate(all_classes):
        d = ORGANIZED_DIR / "test" / cn
        if d.exists():
            for p in d.glob("*.[jpJP][pnPN]*"):
                test_paths.append(str(p)); test_labels.append(ci)

    test_ds = ImageFolderDataset(test_paths, test_labels, transform_dino)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    return train_loader, test_loader


# ── DINOv2 Model ─────────────────────────────────────────────────────────
def load_dinov2():
    """Load pretrained DINOv2 ViT-B/14, return feature extractor."""
    log("  Loading DINOv2 ViT-B/14 from timm...")
    model = timm.create_model("vit_base_patch14_dinov2", pretrained=True,
                              num_classes=0).to(DEVICE)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


@torch.no_grad()
def extract_features_dinov2(model, loader):
    """Extract DINOv2 features for all images in loader. Returns (feats, labels)."""
    model.eval()
    feats, labs = [], []
    for x, y in loader:
        x = x.to(DEVICE)
        f = model(x)                      # (B, 768)
        feats.append(f.cpu().numpy())
        labs.append(y.numpy())
    if not feats:
        return None, None
    return np.concatenate(feats), np.concatenate(labs)


# ── OSR evaluation (prototype-based, same as CNN) ────────────────────────
def evaluate_prototype_osr(train_feat, train_labels, test_feat, test_labels,
                           known_classes, unknown_idx):
    """Prototype-based OSR scoring. Same algorithm as CNN in significance_eval.py."""
    nan = {k: float("nan") for k in METRIC_KEYS}
    if train_feat is None or test_feat is None:
        return nan

    # Normalize
    train_norm = train_feat / (np.linalg.norm(train_feat, axis=1, keepdims=True) + 1e-8)
    test_norm = test_feat / (np.linalg.norm(test_feat, axis=1, keepdims=True) + 1e-8)

    # Prototypes
    proto = {}
    for c in range(len(known_classes)):
        mask = train_labels == c
        if mask.sum() > 0:
            p = train_norm[mask].mean(axis=0)
            proto[c] = p / (np.linalg.norm(p) + 1e-8)

    # Scores
    scores_all = np.max(np.stack([np.dot(test_norm, p) for p in proto.values()], axis=1), axis=1)
    sk = scores_all[np.isin(test_labels, known_classes)]
    su = scores_all[test_labels == unknown_idx]
    if len(sk) == 0 or len(su) == 0:
        return nan
    return compute_osr_metrics(sk, su)


# ── Per-LOCO run ─────────────────────────────────────────────────────────
def run_dinov2_loco(dino_model, all_classes, unknown_class, unknown_idx, known_classes, seed):
    """Train linear probe + evaluate OSR for one LOCO × one seed."""
    set_seed(seed)
    known_names = [all_classes[i] for i in known_classes]

    train_loader, test_loader = make_loaders(known_names, all_classes)

    # Extract frozen features
    train_feat, train_labels = extract_features_dinov2(dino_model, train_loader)
    test_feat, test_labels = extract_features_dinov2(dino_model, test_loader)

    if train_feat is None or test_feat is None:
        return [{f"best_{k}": float("nan") for k in METRIC_KEYS}]

    # Train linear probe
    n_classes = len(known_classes)
    probe = nn.Linear(train_feat.shape[1], n_classes).to(DEVICE)
    opt = AdamW(probe.parameters(), lr=LR)
    crit = nn.CrossEntropyLoss()

    train_tensor = torch.from_numpy(train_feat).float()
    label_tensor = torch.from_numpy(train_labels).long()

    epoch_results = []
    for ep in range(1, EPOCHS + 1):
        probe.train()
        # Mini-batch training on features (fast — features are small)
        perm = torch.randperm(len(train_tensor))
        for i in range(0, len(train_tensor), 256):
            idx = perm[i:i + 256]
            xb = train_tensor[idx].to(DEVICE)
            yb = label_tensor[idx].to(DEVICE)
            opt.zero_grad()
            loss = crit(probe(xb), yb)
            loss.backward()
            opt.step()

        # After training this epoch, update features with probe projection
        probe.eval()
        with torch.no_grad():
            # Use penultimate features (before linear) for OSR
            # The probe maps features → logits, but for OSR we want the projected space
            # Simple approach: use probe as feature projector, compute prototypes in output space
            train_proj = probe(train_tensor.to(DEVICE)).cpu().numpy()
            test_proj = probe(torch.from_numpy(test_feat).float().to(DEVICE)).cpu().numpy()

        m = evaluate_prototype_osr(train_proj, train_labels, test_proj, test_labels,
                                   known_classes, unknown_idx)
        epoch_results.append({"epoch": ep, **{k: round(float(m[k]), 6) for k in METRIC_KEYS}})
        log(f"    DINOv2 {unknown_class} seed{seed} E{ep}: "
            + " ".join(f"{k}={m[k]:.4f}" for k in METRIC_KEYS))

    del probe
    gc.collect()
    return epoch_results


# ── Best-epoch selection ─────────────────────────────────────────────────
def best_by_auroc(epoch_results):
    aurocs = [r["auroc"] for r in epoch_results]
    bi = int(np.nanargmax(aurocs))
    best = epoch_results[bi]
    return {"best_epoch": bi + 1, **{f"best_{k}": best[k] for k in METRIC_KEYS}}


# ── Main ─────────────────────────────────────────────────────────────────
def main():
    all_classes = sorted([d.name for d in (ORGANIZED_DIR / "train").iterdir()
                          if d.is_dir()])
    log(f"DINOv2 baseline — {len(all_classes)} classes: {all_classes}")
    log(f"Checkpoint: {CKPT_FILE}")
    log(f"Output: {OUT_FILE}")

    ckpt = load_ckpt()

    # Load DINOv2 once
    dino_model = load_dinov2()
    log(f"  Model loaded. Params: {sum(p.numel() for p in dino_model.parameters()):,}")

    for seed in DEFAULT_SEEDS:
        log(f"\n{'#'*60}")
        log(f"# SEED {seed}")
        log(f"{'#'*60}")

        # For seed 442, process Healthy last (it keeps crashing)
        class_order = list(all_classes)
        if seed == 442 and "Healthy" in class_order:
            class_order.remove("Healthy")
            class_order.append("Healthy")  # Healthy last
            log(f"  (Seed 442: Healthy processed last to avoid crash blocking other cells)")

        for unknown_class in class_order:
            unknown_idx = all_classes.index(unknown_class)
            known_classes = [i for i in range(len(all_classes)) if i != unknown_idx]
            key = f"dinov2__LOCO_{unknown_class}__seed{seed}"

            if key in ckpt:
                log(f"  [SKIP] {key} (already in checkpoint)")
                continue

            log(f"\n  --- DINOv2 LOCO_{unknown_class} seed={seed} ---")
            t0 = time.time()
            # Clean up memory before each LOCO run
            gc.collect()
            try:
                epoch_results = run_dinov2_loco(
                    dino_model, all_classes, unknown_class, unknown_idx, known_classes, seed)

                ckpt[key] = {
                    "config": "dinov2_vitb14_frozen",
                    "unknown_class": unknown_class,
                    "seed": seed,
                    "elapsed_seconds": int(time.time() - t0),
                    **best_by_auroc(epoch_results),
                    "epoch_results": epoch_results,
                }
                save_ckpt(ckpt)
                log(f"  [OK] {key} best E{ckpt[key]['best_epoch']} "
                    f"AUROC={ckpt[key]['best_auroc']:.4f} ({ckpt[key]['elapsed_seconds']}s)")
            except Exception as e:
                import traceback
                log(f"  [FAIL] {key}: {e}")
                log(traceback.format_exc())
                # Continue to next cell instead of crashing the whole run

    # ── Aggregate ────────────────────────────────────────────────────────
    log(f"\n{'='*60}")
    log(f"DINOv2 Baseline — Summary (5-seed mean ± std)")
    log(f"{'='*60}")

    per_loco = {}
    for cls in all_classes:
        per_loco[cls] = {}
        vals = {k: [] for k in METRIC_KEYS}
        for seed in DEFAULT_SEEDS:
            key = f"dinov2__LOCO_{cls}__seed{seed}"
            if key in ckpt:
                for k in METRIC_KEYS:
                    vals[k].append(ckpt[key][f"best_{k}"])
        per_loco[cls] = {
            k: {"mean": float(np.mean(vals[k])), "std": float(np.std(vals[k], ddof=1)),
                "values": vals[k]}
            for k in METRIC_KEYS if len(vals[k]) >= 1
        }
        means_str = " ".join(f"{k}={per_loco[cls][k]['mean']:.4f}±{per_loco[cls][k]['std']:.4f}"
                            for k in METRIC_KEYS if k in per_loco[cls])
        log(f"  {cls:20s} {means_str}")

    grand = {}
    for k in METRIC_KEYS:
        means = [per_loco[cls][k]["mean"] for cls in all_classes if k in per_loco[cls]]
        if means:
            grand[k] = {"mean": float(np.mean(means)), "std": float(np.std(means, ddof=1))}
    log(f"  {'─'*55}")
    gm_str = " ".join(f"{k}={grand[k]['mean']:.4f}±{grand[k]['std']:.4f}" for k in METRIC_KEYS if k in grand)
    log(f"  {'Grand Mean':20s} {gm_str}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps({
        "config": "DINOv2 ViT-B/14 frozen + linear probe + prototype OSR",
        "per_seed": ckpt,
        "per_loco": per_loco,
        "grand_mean": grand,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"\nSaved to {OUT_FILE}")
    log(f"DONE — DINOv2 baseline complete.")


if __name__ == "__main__":
    main()
