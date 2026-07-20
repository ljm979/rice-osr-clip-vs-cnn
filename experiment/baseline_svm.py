# -*- coding: utf-8 -*-
"""SVM + handcrafted features baseline for rice leaf disease OSR.

Feature set (~230-dim, all skimage/numpy-accelerated):
  - RGB histogram (32 bins × 3 channels)               96d
  - HSV histogram (32 bins × 3 channels)               96d
  - RGB colour moments (mean, std per channel)           6d
  - GLCM texture (contrast, homogeneity, energy, corr)  12d  [skimage, fast]
  - LBP histogram (10 bins)                             10d  [skimage, fast]
  - Gradient orientation histogram (8 bins)              8d
  - Spatial pyramid (1×1 + 2×2 grid means per RGB)     45d

OSR protocol: train multi-class SVM (RBF kernel) on known-class train set,
use decision_function max as confidence score. Same LOCO × 6 diseases as
the main CLIP-vs-CNN experiment.

Output: `output/baseline_svm.json` — per-LOCO 5-metric results.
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
OUT_FILE = OUTPUT_DIR / "baseline_svm.json"
LOG_FILE = Path(__file__).parent / "baseline_svm.log"

_log_fh = open(LOG_FILE, "a", encoding="utf-8", buffering=1)


def log(*a):
    msg = " ".join(str(x) for x in a)
    _log_fh.write(msg + "\n"); _log_fh.flush()
    print(msg, flush=True)


# ══════════════════════════════════════════════════════════════════════════
# Feature extraction (all vectorized / C-accelerated via skimage)
# ══════════════════════════════════════════════════════════════════════════

def rgb_histogram(arr, bins=32):
    """3-channel RGB histogram, normalised."""
    feats = []
    for c in range(3):
        hist, _ = np.histogram(arr[:, :, c], bins=bins, range=(0, 256))
        feats.append(hist.astype(np.float32) / arr.shape[0] / arr.shape[1])
    return np.concatenate(feats)


def hsv_histogram(arr, bins=32):
    """HSV histogram via numpy, faster than per-pixel loop."""
    r = arr[:, :, 0].astype(np.float32) / 255.0
    g = arr[:, :, 1].astype(np.float32) / 255.0
    b = arr[:, :, 2].astype(np.float32) / 255.0

    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin
    safe_delta = np.where(delta > 0, delta, 1.0)  # avoid div-by-zero

    # Hue
    h = np.where(
        cmax == r,
        ((g - b) / safe_delta) % 6,
        np.where(cmax == g, (b - r) / safe_delta + 2, (r - g) / safe_delta + 4)
    )
    h = (h / 6.0) % 1.0
    h[delta == 0] = 0

    # Saturation
    s = np.where(cmax > 0, delta / np.maximum(cmax, 1e-8), 0)

    # Value
    v = cmax

    feats = []
    for channel, rng in [(h, (0, 1)), (s, (0, 1)), (v, (0, 1))]:
        hist, _ = np.histogram(channel, bins=bins, range=rng)
        feats.append(hist.astype(np.float32) / arr.shape[0] / arr.shape[1])
    return np.concatenate(feats)


def colour_moments(arr):
    """Mean, std per RGB channel, normalised to [0,1]."""
    feats = []
    for c in range(3):
        ch = arr[:, :, c].astype(np.float32)
        feats.extend([ch.mean() / 255.0, ch.std() / 255.0])
    return np.array(feats, dtype=np.float32)


def glcm_features(gray, distances=(1, 3)):
    """GLCM properties via skimage (C-accelerated, very fast)."""
    glcm = graycomatrix(gray, distances=distances, angles=[0, np.pi/2],
                        levels=256, symmetric=True, normed=True)
    feats = []
    for prop in ['contrast', 'homogeneity', 'energy', 'correlation']:
        vals = graycoprops(glcm, prop).ravel()  # (n_distances * n_angles,)
        feats.extend(vals.tolist())
    return np.array(feats, dtype=np.float32)


def lbp_histogram(gray, bins=10, radius=1, n_points=8):
    """Uniform LBP histogram via skimage."""
    lbp = local_binary_pattern(gray, n_points, radius, method='uniform')
    hist, _ = np.histogram(lbp, bins=bins, range=(0, bins))
    return (hist.astype(np.float32) / hist.sum())


def gradient_histogram(gray, bins=8):
    """Gradient orientation histogram, magnitude-weighted."""
    gy, gx = np.gradient(gray.astype(np.float32))
    mag = np.sqrt(gx ** 2 + gy ** 2)
    orient = (np.arctan2(gy, gx) + np.pi) / (2 * np.pi)
    hist, _ = np.histogram(orient, bins=bins, range=(0, 1), weights=mag)
    return (hist.astype(np.float32) / (hist.sum() + 1e-10))


def spatial_pyramid(arr):
    """1×1 + 2×2 grid mean per RGB channel."""
    feats = []
    for grid in [1, 2]:
        h_step = arr.shape[0] // grid
        w_step = arr.shape[1] // grid
        for gi in range(grid):
            for gj in range(grid):
                patch = arr[gi * h_step:(gi + 1) * h_step,
                            gj * w_step:(gj + 1) * w_step]
                feats.extend((patch.mean(axis=(0, 1)) / 255.0).astype(np.float32).tolist())
    return np.array(feats, dtype=np.float32)


def extract_features(img_path, target_size=224):
    """Extract full ~230-dim feature vector from one image."""
    try:
        img = Image.open(img_path).convert("RGB")
        img = img.resize((target_size, target_size), Image.BILINEAR)
        arr = np.array(img)                    # (H, W, 3) uint8
        gray = np.array(img.convert("L"))      # (H, W) uint8

        feats = np.concatenate([
            rgb_histogram(arr),
            hsv_histogram(arr),
            colour_moments(arr),
            glcm_features(gray),
            lbp_histogram(gray),
            gradient_histogram(gray),
            spatial_pyramid(arr),
        ])
        return feats.astype(np.float32)
    except Exception:
        return None


def load_split_features(class_names, split):
    """Load images, extract features. Returns (X, y)."""
    X, y = [], []
    for ci, cn in enumerate(class_names):
        d = ORGANIZED_DIR / split / cn
        if not d.exists():
            continue
        for p in d.glob("*.[jpJP][pnPN]*"):
            feat = extract_features(str(p))
            if feat is not None:
                X.append(feat)
                y.append(ci)
    if not X:
        return None, None
    return np.stack(X), np.array(y)


# ══════════════════════════════════════════════════════════════════════════
# SVM OSR
# ══════════════════════════════════════════════════════════════════════════

def evaluate_svm_osr(svm, scaler, X_test, y_test, known_classes, unknown_idx):
    """Compute 5 OSR metrics from SVM decision_function scores."""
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


def run_svm_loco(all_classes, unknown_class, unknown_idx, known_classes):
    """Train SVM on known classes, evaluate OSR."""
    known_names = [all_classes[i] for i in known_classes]

    log(f"  SVM LOCO_{unknown_class}: extracting train features...")
    t0 = time.time()
    X_train, y_train = load_split_features(known_names, "train")
    if X_train is None:
        log(f"    [SKIP] no train data")
        return {k: float("nan") for k in METRIC_KEYS}

    log(f"    train: {X_train.shape[0]} samples × {X_train.shape[1]} dims, "
        f"fitting SVM...")
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)

    svm = SVC(kernel="rbf", C=1.0, gamma="scale", probability=False,
              decision_function_shape="ovr", random_state=42)
    svm.fit(X_train_s, y_train)
    log(f"    SVM fitted ({svm.n_support_.sum()} SVs, {time.time() - t0:.0f}s)")

    log(f"    extracting test features...")
    X_test, y_test = load_split_features(all_classes, "test")
    if X_test is None:
        log(f"    [SKIP] no test data")
        return {k: float("nan") for k in METRIC_KEYS}

    result = evaluate_svm_osr(svm, scaler, X_test, y_test, known_classes, unknown_idx)
    elapsed = time.time() - t0
    log(f"    [DONE] AUROC={result['auroc']:.4f}  AUPR={result['aupr']:.4f}  "
        f"FPR@95={result['fpr_at_tpr95']:.4f}  ({elapsed:.0f}s)")
    return result


# ══════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════

def main():
    all_classes = sorted([d.name for d in (ORGANIZED_DIR / "train").iterdir()
                          if d.is_dir()])
    log(f"SVM baseline — {len(all_classes)} classes: {all_classes}")
    log(f"Output: {OUT_FILE}")

    results = {}
    for unknown_class in all_classes:
        unknown_idx = all_classes.index(unknown_class)
        known_classes = [i for i in range(len(all_classes)) if i != unknown_idx]

        log(f"\n{'='*60}")
        log(f"LOCO_{unknown_class}")
        log(f"{'='*60}")

        t0 = time.time()
        metrics = run_svm_loco(all_classes, unknown_class, unknown_idx, known_classes)
        elapsed = int(time.time() - t0)

        results[unknown_class] = {
            "unknown_class": unknown_class,
            "config": "svm_rbf",
            "elapsed_seconds": elapsed,
            **{f"best_{k}": round(float(metrics[k]), 6) for k in METRIC_KEYS},
        }

    # ── Summary ──
    log(f"\n{'='*60}")
    log(f"SVM Baseline — Summary")
    log(f"{'='*60}")
    for cls in all_classes:
        r = results[cls]
        log(f"  {cls:20s} AUROC={r['best_auroc']:.4f}  AUPR={r['best_aupr']:.4f}  "
            f"FPR@95={r['best_fpr_at_tpr95']:.4f}")

    grand = {k: float(np.mean([results[c][f"best_{k}"] for c in all_classes]))
             for k in METRIC_KEYS}
    log(f"  {'─'*55}")
    log(f"  {'Grand Mean':20s} AUROC={grand['auroc']:.4f}  AUPR={grand['aupr']:.4f}  "
        f"FPR@95={grand['fpr_at_tpr95']:.4f}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps({
        "config": "SVM (RBF kernel) + handcrafted features (colour + texture + spatial)",
        "per_loco": results,
        "grand_mean": grand,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"\nSaved to {OUT_FILE}")


if __name__ == "__main__":
    main()
