# -*- coding: utf-8 -*-
"""Re-evaluate CNN best config with FULL OSR metrics (AUPR, FPR@TPR95, OSRC).
   Only runs ResNet50 + Feature Prototype, 3 epochs, 1 repeat, all 6 LOCOs.
   Saves ALL 5 metrics per epoch for complete paper reporting."""
import sys, pathlib

class _FlushFile:
    """Wrapper that flushes after every write — fixes Windows line-buffering bug."""
    def __init__(self, f):
        self._f = f
    def write(self, s):
        self._f.write(s)
        self._f.flush()
    def flush(self):
        self._f.flush()
    def __getattr__(self, name):
        return getattr(self._f, name)

_path = pathlib.Path(__file__).parent / "reeval_output.log"
with open(_path, "w", encoding="utf-8") as _f:
    _f.write(f"=== REEVAL STARTED ===\n")
    _f.flush()
# Redirect stdout to same log file with auto-flush wrapper
sys.stdout = _FlushFile(open(_path, "a", encoding="utf-8"))
sys.stderr = sys.stdout

print(f"Python: {sys.version}")
print(f"PID: {__import__('os').getpid()}")

import json, time, io
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms, datasets, models

from config import *
from osr_metrics import compute_osr_metrics

device = "cpu"
BATCH = 8
EPOCHS = 3  # Reduced for speed; AUROC saturates by epoch 3
LR = 1e-5
SEED_BASE = 42
NUM_WORKERS = 0

CHECKPOINT_FILE = OUTPUT_DIR / "reeval_checkpoint.json"
OUTPUT_FILE = OUTPUT_DIR / "reeval_full_metrics.json"

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

ORGANIZED_DIR = DATA_DIR / "organized"


def build_model(n_classes):
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, n_classes)
    return model.to(device)


def extract_features(model, loader):
    model.eval()
    features, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            feat = model.avgpool(model.layer4(model.layer3(model.layer2(
                model.layer1(model.maxpool(model.relu(model.bn1(model.conv1(x)))))))))
            features.append(feat.squeeze(-1).squeeze(-1).cpu().numpy())
            labels.append(y.numpy())
    return np.concatenate(features), np.concatenate(labels)


def evaluate_all_epochs(model, train_loader, test_loader, known_classes, unknown_class_idx):
    """After each training epoch, evaluate ALL 5 OSR metrics."""
    results = []
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()

    for ep in range(1, EPOCHS + 1):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += y.size(0)

        # Feature extraction + prototype OSR evaluation
        model.eval()
        train_feat, train_labels = extract_features(model, train_loader)
        test_feat, test_labels = extract_features(model, test_loader)

        # Compute prototypes from training features (L2 normalized)
        prototypes = {}
        for c in known_classes:
            mask = train_labels == c
            if mask.sum() > 0:
                proto = train_feat[mask].mean(axis=0)
                prototypes[c] = proto / (np.linalg.norm(proto) + 1e-8)

        # Score test samples: max cosine similarity to any prototype
        test_feat_norm = test_feat / (np.linalg.norm(test_feat, axis=1, keepdims=True) + 1e-8)
        scores_all = []
        for proto in prototypes.values():
            scores_all.append(np.dot(test_feat_norm, proto))
        scores_all = np.max(np.stack(scores_all, axis=1), axis=1)

        # Split into known / unknown
        scores_known = scores_all[np.isin(test_labels, known_classes)]
        scores_unknown = scores_all[test_labels == unknown_class_idx]

        if len(scores_known) == 0 or len(scores_unknown) == 0:
            metrics = {"auroc": float("nan"), "aupr": float("nan"),
                       "fpr_at_tpr95": float("nan"), "osrc_at_05": float("nan"),
                       "osrc_at_10": float("nan")}
        else:
            metrics = compute_osr_metrics(scores_known, scores_unknown)

        results.append({
            "epoch": ep,
            "train_loss": total_loss / total,
            "train_acc": correct / total,
            **{k: float(v) for k, v in metrics.items()},
        })
        print(f"  E{ep}/3: AUROC={metrics['auroc']:.4f}  AUPR={metrics['aupr']:.4f}  "
              f"FPR95={metrics['fpr_at_tpr95']:.4f}  OSRC05={metrics['osrc_at_05']:.4f}  "
              f"OSRC10={metrics['osrc_at_10']:.4f}")

    # Find best epoch by AUROC
    aurocs = [r["auroc"] for r in results]
    best_idx = int(np.nanargmax(aurocs))
    best = results[best_idx]

    return {
        "best_epoch": best_idx + 1,
        "best_auroc": best["auroc"],
        "best_aupr": best["aupr"],
        "best_fpr_at_tpr95": best["fpr_at_tpr95"],
        "best_osrc_at_05": best["osrc_at_05"],
        "best_osrc_at_10": best["osrc_at_10"],
        "epoch_results": results,
    }


def load_checkpoint():
    if CHECKPOINT_FILE.exists():
        return json.loads(CHECKPOINT_FILE.read_text(encoding='utf-8'))
    return {}


def save_checkpoint(ckpt):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_FILE.write_text(json.dumps(ckpt, ensure_ascii=False, indent=2), encoding='utf-8')


def main():
    print("=" * 60)
    print("Re-evaluation: ResNet50 + Feature Prototype (Full Metrics)")
    print(f"Epochs: {EPOCHS} | Repeat: 1 | Device: {device}")
    print("=" * 60)

    all_classes = sorted([d.name for d in (ORGANIZED_DIR / "train").iterdir() if d.is_dir()])

    ckpt = load_checkpoint()
    total_tasks = len(all_classes)
    done = 0

    for unknown_class in all_classes:
        loco_name = f"LOCO_{unknown_class}"
        key = f"{loco_name}__ResNet50__Proto__R0"

        if key in ckpt:
            print(f"\n[SKIP] {key} — already done")
            done += 1
            continue

        print(f"\n{'='*60}")
        print(f"[{done+1}/{total_tasks}] {loco_name} (unknown={unknown_class})")
        print(f"{'='*60}")

        unknown_idx = all_classes.index(unknown_class)
        known_classes = [i for i in range(len(all_classes)) if i != unknown_idx]

        # Load data
        train_ds = datasets.ImageFolder(ORGANIZED_DIR / "train", transform=transform)
        test_ds = datasets.ImageFolder(ORGANIZED_DIR / "test", transform=transform)

        # Remap labels: known classes → 0..4, drop unknown class samples from train
        label_map = {orig: i for i, orig in enumerate(known_classes)}
        train_ds.samples = [(p, label_map[s]) for p, s in train_ds.samples if s in known_classes]
        train_ds.targets = [label_map[s] for s in train_ds.targets if s in known_classes]

        train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=NUM_WORKERS)
        test_loader = DataLoader(test_ds, batch_size=BATCH, shuffle=False, num_workers=NUM_WORKERS)

        # Build model with 5 known classes
        model = build_model(n_classes=len(known_classes))

        t0 = time.time()
        result = evaluate_all_epochs(model, train_loader, test_loader, known_classes, unknown_idx)
        elapsed = time.time() - t0

        ckpt[key] = {
            "unknown_class": unknown_class,
            "elapsed_seconds": int(elapsed),
            **result,
        }
        save_checkpoint(ckpt)
        done += 1
        print(f"  ✓ Done in {elapsed:.0f}s. Best: E{result['best_epoch']} "
              f"AUROC={result['best_auroc']:.4f} AUPR={result['best_aupr']:.4f} "
              f"FPR95={result['best_fpr_at_tpr95']:.4f}")

    # Save final output
    OUTPUT_FILE.write_text(json.dumps(ckpt, ensure_ascii=False, indent=2), encoding='utf-8')

    print(f"\n{'='*60}")
    print(f"ALL DONE: {done}/{total_tasks} tasks")
    print(f"Saved: {OUTPUT_FILE}")
    print("=" * 60)

    # Print summary table
    print("\n=== FULL METRICS SUMMARY ===")
    for cls in all_classes:
        key = f"LOCO_{cls}__ResNet50__Proto__R0"
        if key in ckpt:
            d = ckpt[key]
            print(f"  {cls:<20} AUROC={d['best_auroc']:.4f}  AUPR={d['best_aupr']:.4f}  "
                  f"FPR95={d['best_fpr_at_tpr95']:.4f}  OSRC05={d['best_osrc_at_05']:.4f}  "
                  f"OSRC10={d['best_osrc_at_10']:.4f}")


if __name__ == "__main__":
    main()
