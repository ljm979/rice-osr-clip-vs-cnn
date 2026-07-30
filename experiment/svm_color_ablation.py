# -*- coding: utf-8 -*-
"""SVM color-confounding sensitivity analysis.

Ablation experiment: compare RGB (full features) vs Grayscale (texture-only)
SVM on same-domain LOCO. If AUROC drops dramatically, color confound is real.

Grayscale features (texture-only, ~30-dim):
  - GLCM texture (contrast, homogeneity, energy, correlation)  12d
  - LBP histogram (10 bins)                                     10d
  - Gradient orientation histogram (8 bins)                      8d
                                                         Total: 30d

RGB features (full, ~273-dim):
  - All of above + RGB/HSV histogram + colour moments + spatial pyramid

Output: output/svm_ablation.json
"""

import json
import time
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

from osr_metrics import compute_osr_metrics
from config import DATA_DIR, OUTPUT_DIR

ORGANIZED_DIR = DATA_DIR / "organized"

METRIC_KEYS = ["auroc", "aupr", "fpr_at_tpr95", "osrc_at_05", "osrc_at_10"]
OUT_FILE = OUTPUT_DIR / "svm_ablation.json"


def log(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)


# ══════════════════════════════════════════════════════════════════════════
# Grayscale-only feature extraction (texture only, no colour)
# ══════════════════════════════════════════════════════════════════════════

def glcm_features(gray, distances=(1, 3)):
    glcm = graycomatrix(gray, distances=distances,
                        angles=[0, np.pi / 2],
                        levels=256, symmetric=True, normed=True)
    feats = []
    for prop in ['contrast', 'homogeneity', 'energy', 'correlation']:
        vals = graycoprops(glcm, prop).ravel()
        feats.extend(vals.tolist())
    return np.array(feats, dtype=np.float32)


def lbp_histogram(gray, bins=10, radius=1, n_points=8):
    lbp = local_binary_pattern(gray, n_points, radius, method='uniform')
    hist, _ = np.histogram(lbp, bins=bins, range=(0, bins))
    return (hist.astype(np.float32) / hist.sum())


def gradient_histogram(gray, bins=8):
    gy, gx = np.gradient(gray.astype(np.float32))
    mag = np.sqrt(gx ** 2 + gy ** 2)
    orient = (np.arctan2(gy, gx) + np.pi) / (2 * np.pi)
    hist, _ = np.histogram(orient, bins=bins, range=(0, 1), weights=mag)
    return (hist.astype(np.float32) / (hist.sum() + 1e-10))


def extract_gray_features(img_path, target_size=224):
    """Extract texture-only feature vector (~30-dim, no colour)."""
    try:
        img = Image.open(img_path).convert("L")  # grayscale
        img = img.resize((target_size, target_size), Image.BILINEAR)
        gray = np.array(img)

        feats = np.concatenate([
            glcm_features(gray),
            lbp_histogram(gray),
            gradient_histogram(gray),
        ])
        return feats.astype(np.float32)
    except Exception:
        return None


def load_split_features(class_names, split, feature_fn):
    """Load images, extract features. Returns (X, y)."""
    X, y = [], []
    for ci, cn in enumerate(class_names):
        d = ORGANIZED_DIR / split / cn
        if not d.exists():
            continue
        for p in d.glob("*.[jpJP][pnPN]*"):
            feat = feature_fn(str(p))
            if feat is not None:
                X.append(feat)
                y.append(ci)
    if not X:
        return None, None
    return np.stack(X), np.array(y)


# ══════════════════════════════════════════════════════════════════════════
# SVM OSR (identical to baseline_svm.py)
# ══════════════════════════════════════════════════════════════════════════

def evaluate_svm_osr(svm, scaler, X_test, y_test, known_classes, unknown_idx):
    nan = {k: float("nan") for k in METRIC_KEYS}
    if X_test is None or len(X_test) == 0:
        return nan
    X_s = scaler.transform(X_test)
    scores_all = np.max(svm.decision_function(X_s), axis=1)
    sk = scores_all[np.isin(y_test, known_classes)]
    su = scores_all[y_test == unknown_idx]
    if len(sk) == 0 or len(su) == 0:
        return nan
    return compute_osr_metrics(sk, su)


def run_svm_loco(all_classes, unknown_class, unknown_idx,
                 known_classes, feature_fn, label):
    known_names = [all_classes[i] for i in known_classes]

    log(f"  [{label}] LOCO_{unknown_class}: extracting train features...")
    t0 = time.time()
    X_train, y_train = load_split_features(known_names, "train", feature_fn)
    if X_train is None:
        log(f"    [SKIP] no train data")
        return {k: float("nan") for k in METRIC_KEYS}

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)

    svm = SVC(kernel="rbf", C=1.0, gamma="scale", probability=False,
              decision_function_shape="ovr", random_state=42)
    svm.fit(X_train_s, y_train)
    log(f"    SVM fitted ({svm.n_support_.sum()} SVs, {time.time() - t0:.0f}s)")

    X_test, y_test = load_split_features(all_classes, "test", feature_fn)
    if X_test is None:
        log(f"    [SKIP] no test data")
        return {k: float("nan") for k in METRIC_KEYS}

    result = evaluate_svm_osr(svm, scaler, X_test, y_test,
                              known_classes, unknown_idx)
    elapsed = time.time() - t0
    log(f"    [DONE] AUROC={result['auroc']:.4f}  ({elapsed:.0f}s)")
    return result


# ══════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════

def main():
    all_classes = sorted([d.name for d in (ORGANIZED_DIR / "train").iterdir()
                          if d.is_dir()])
    log(f"SVM colour ablation — {len(all_classes)} classes: {all_classes}")
    log(f"Output: {OUT_FILE}")

    # Run grayscale SVM
    log(f"\n{'=' * 60}")
    log("PHASE 1: Grayscale-only (texture features, ~30-dim)")
    log(f"{'=' * 60}")

    gray_results = {}
    for unknown_class in all_classes:
        unknown_idx = all_classes.index(unknown_class)
        known_classes = [i for i in range(len(all_classes))
                        if i != unknown_idx]
        log(f"\nLOCO_{unknown_class}")
        result = run_svm_loco(all_classes, unknown_class, unknown_idx,
                              known_classes, extract_gray_features, "GRAY")
        gray_results[unknown_class] = {
            "unknown_class": unknown_class,
            **{f"best_{k}": round(float(result[k]), 6) for k in METRIC_KEYS},
        }

    gray_grand = {k: float(np.mean(
        [gray_results[c][f"best_{k}"] for c in all_classes]))
                  for k in METRIC_KEYS}

    # ── Load existing RGB results ──
    rgb_path = OUTPUT_DIR / "baseline_svm.json"
    if rgb_path.exists():
        rgb_data = json.loads(rgb_path.read_text(encoding="utf-8"))
        rgb_grand = rgb_data["grand_mean"]
    else:
        log("WARNING: baseline_svm.json not found, skipping RGB comparison")
        rgb_grand = None

    # ── Summary ──
    log(f"\n{'=' * 60}")
    log("COLOUR ABLATION — Summary")
    log(f"{'=' * 60}")

    for cls in all_classes:
        g = gray_results[cls]
        log(f"  {cls:20s}  GRAY AUROC={g['best_auroc']:.4f}")

    log(f"  {'─' * 55}")
    log(f"  {'Grand Mean (GRAY)':30s} AUROC={gray_grand['auroc']:.4f}")
    if rgb_grand:
        delta = gray_grand['auroc'] - rgb_grand['auroc']
        log(f"  {'Grand Mean (RGB)':30s} AUROC={rgb_grand['auroc']:.4f}")
        log(f"  {'Delta (Gray - RGB)':30s} {delta:+.4f} ({delta/rgb_grand['auroc']*100:+.1f}%)")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps({
        "description": "SVM colour-confounding sensitivity analysis",
        "grayscale_features": "GLCM + LBP + gradient orientation (texture-only, ~30-dim)",
        "rgb_features": "full ~273-dim (grayscale above + RGB/HSV histogram + colour moments + spatial pyramid)",
        "grayscale_per_loco": gray_results,
        "grayscale_grand_mean": gray_grand,
        "rgb_grand_mean": rgb_grand,
        "delta_gray_minus_rgb": {
            k: round(gray_grand[k] - rgb_grand[k], 6) for k in METRIC_KEYS
        } if rgb_grand else None,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"\nSaved to {OUT_FILE}")


if __name__ == "__main__":
    main()
