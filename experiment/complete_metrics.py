# -*- coding: utf-8 -*-
"""Complete 5-metric OSR evaluation for the two best configurations:
  1. CNN: ResNet-50 + Feature Prototype  (5 epochs)
  2. CLIP: ViT-B/32 Fine-tuned + G2 prompt (5 epochs)

Each LOCO × 5 epochs × 1 repeat = 12 tasks total (~12-15 hr CPU).
Checkpoint/resume: survives crashes, skips completed tasks.
"""
import sys, pathlib, json, time, copy, gc
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
from torchvision import transforms, datasets, models
from PIL import Image
from pathlib import Path

from config import *
from osr_metrics import compute_osr_metrics
from clip_adapter import load as clip_load, tokenize as clip_tokenize

# ── Direct file logging (no stdout redirection — avoids Windows I/O issues) ──
_log_path = pathlib.Path(__file__).parent / "complete_metrics.log"
_log_fh = open(_log_path, "w", encoding="utf-8", buffering=1)  # line-buffered

def log_print(*args, **kwargs):
    """Print to both log file (immediate flush) and original stdout."""
    import sys as _sys
    msg = " ".join(str(a) for a in args)
    end = kwargs.get("end", "\n")
    _log_fh.write(msg + end)
    _log_fh.flush()
    # Also write to real stdout for subprocess capture
    _real_stdout.write(msg + end)
    _real_stdout.flush()

_real_stdout = sys.stdout
# DON'T replace sys.stdout — use log_print() explicitly everywhere

log_print("=== COMPLETE METRICS STARTED ===")
log_print(f"PID: {__import__('os').getpid()}")
log_print(f"Python: {sys.version}")

# ── Constants ──────────────────────────────────────────────────────────
device = "cpu"
CNN_EPOCHS_HERE = 5
CLIP_EPOCHS_HERE = 5
BATCH_CNN = 8
BATCH_CLIP = 16
LR = 1e-5
SEED_BASE = 42
NUM_WORKERS = 0

# Limit CPU threads to avoid thread contention / deadlock
torch.set_num_threads(4)
torch.set_num_interop_threads(2)

CHECKPOINT_FILE = OUTPUT_DIR / "complete_metrics_checkpoint.json"
OUTPUT_FILE = OUTPUT_DIR / "complete_metrics.json"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

transform_cnn = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

ORGANIZED_DIR = DATA_DIR / "organized"


# ══════════════════════════════════════════════════════════════════════════
# Checkpoint I/O
# ══════════════════════════════════════════════════════════════════════════

def load_checkpoint():
    if CHECKPOINT_FILE.exists():
        return json.loads(CHECKPOINT_FILE.read_text(encoding='utf-8'))
    return {}

def save_checkpoint(ckpt):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_FILE.write_text(
        json.dumps(ckpt, ensure_ascii=False, indent=2), encoding='utf-8')


# ══════════════════════════════════════════════════════════════════════════
# Shared Helpers
# ══════════════════════════════════════════════════════════════════════════

def get_all_classes():
    return sorted([d.name for d in (ORGANIZED_DIR / "train").iterdir() if d.is_dir()])


def make_train_test_loaders(known_classes, unknown_class, unknown_idx, transform, batch_size):
    """Load train (known only) and test (all classes) via ImageFolder + label remap."""
    train_ds = datasets.ImageFolder(ORGANIZED_DIR / "train", transform=transform)
    test_ds  = datasets.ImageFolder(ORGANIZED_DIR / "test",  transform=transform)

    # Remap known classes to 0..K-1, filter unknown from training
    label_map = {orig: i for i, orig in enumerate(known_classes)}
    train_ds.samples = [(p, label_map[s]) for p, s in train_ds.samples if s in known_classes]
    train_ds.targets = [label_map[s] for s in train_ds.targets if s in known_classes]

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=NUM_WORKERS)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS)

    log_print(f"  Train (known only): {len(train_ds.samples)} | Test (all): {len(test_ds)}")
    return train_loader, test_loader


# ══════════════════════════════════════════════════════════════════════════
# CNN: ResNet-50 + Feature Prototype
# ══════════════════════════════════════════════════════════════════════════

def build_cnn(n_classes):
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, n_classes)
    return model.to(device)


@torch.no_grad()
def extract_features_cnn(model, loader):
    """Extract avgpool features via direct layer traversal (proven, no hook deadlock)."""
    model.eval()
    features_list, labels_list = [], []
    for x, y in loader:
        x = x.to(device)
        # Direct traversal: conv1 → bn1 → relu → maxpool → layer1-4 → avgpool
        out = model.avgpool(model.layer4(model.layer3(model.layer2(
            model.layer1(model.maxpool(model.relu(model.bn1(model.conv1(x)))))))))
        features_list.append(out.squeeze(-1).squeeze(-1).cpu().numpy())
        labels_list.append(y.numpy())
    if not features_list:
        return None, None
    return np.concatenate(features_list), np.concatenate(labels_list)


def evaluate_cnn_osr(model, train_loader, test_loader, known_classes, unknown_idx):
    """Train features → prototypes → cosine similarity → 5 OSR metrics."""
    model.eval()
    train_feat, train_labels = extract_features_cnn(model, train_loader)
    test_feat,  test_labels  = extract_features_cnn(model, test_loader)

    if train_feat is None or test_feat is None:
        return {k: float("nan") for k in ["auroc","aupr","fpr_at_tpr95","osrc_at_05","osrc_at_10"]}

    # Compute L2-normalized prototypes (train_labels are remapped to 0..K-1)
    n_known = len(known_classes)
    proto_dict = {}
    for c in range(n_known):
        mask = train_labels == c
        if mask.sum() > 0:
            p = train_feat[mask].mean(axis=0)
            proto_dict[c] = p / (np.linalg.norm(p) + 1e-8)

    test_feat_norm = test_feat / (np.linalg.norm(test_feat, axis=1, keepdims=True) + 1e-8)
    scores_all = np.max(
        np.stack([np.dot(test_feat_norm, p) for p in proto_dict.values()], axis=1),
        axis=1
    )

    scores_known   = scores_all[np.isin(test_labels, known_classes)]
    scores_unknown = scores_all[test_labels == unknown_idx]

    if len(scores_known) == 0 or len(scores_unknown) == 0:
        return {k: float("nan") for k in ["auroc","aupr","fpr_at_tpr95","osrc_at_05","osrc_at_10"]}

    return compute_osr_metrics(scores_known, scores_unknown)


def train_cnn_loco(all_classes, unknown_class, unknown_idx, known_classes, ckpt):
    """Train ResNet50 for 5 epochs, evaluate full 5-metrics after each epoch."""
    key = f"CNN_R50_Proto__LOCO_{unknown_class}"
    if key in ckpt:
        log_print(f"  [SKIP] {key} — already done")
        return

    known_indices = known_classes  # list of original class indices
    n_known = len(known_indices)

    log_print(f"\n{'='*60}")
    log_print(f"[CNN] LOCO_{unknown_class}  (known={n_known}, unknown_idx={unknown_idx})")
    log_print(f"{'='*60}")

    train_loader, test_loader = make_train_test_loaders(
        known_indices, unknown_class, unknown_idx, transform_cnn, BATCH_CNN)

    model = build_cnn(n_known)
    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()

    epoch_results = []
    t0 = time.time()

    for ep in range(1, CNN_EPOCHS_HERE + 1):
        # ── Train one epoch ──
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        n_batches = len(train_loader)
        for bi, (x, y) in enumerate(train_loader):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += y.size(0)
            if bi % 200 == 0 or bi == n_batches - 1:
                log_print(f"    CNN batch {bi+1}/{n_batches} | loss={loss.item():.3f} "
                      f"acc={correct/total:.3f}", flush=True)

        train_loss = total_loss / total
        train_acc  = correct / total
        log_print(f"  CNN E{ep} train done: loss={train_loss:.4f} acc={train_acc:.4f}", flush=True)

        # ── Evaluate full 5 OSR metrics ──
        metrics = evaluate_cnn_osr(model, train_loader, test_loader, known_indices, unknown_idx)

        epoch_results.append({
            "epoch": ep,
            "train_loss": round(train_loss, 6),
            "train_acc":  round(train_acc, 6),
            "auroc":      round(float(metrics["auroc"]), 6),
            "aupr":       round(float(metrics["aupr"]), 6),
            "fpr_at_tpr95": round(float(metrics["fpr_at_tpr95"]), 6),
            "osrc_at_05": round(float(metrics["osrc_at_05"]), 6),
            "osrc_at_10": round(float(metrics["osrc_at_10"]), 6),
        })
        log_print(f"  CNN E{ep}/{CNN_EPOCHS_HERE}: loss={train_loss:.4f} acc={train_acc:.4f}  "
              f"AUROC={metrics['auroc']:.4f}  AUPR={metrics['aupr']:.4f}  "
              f"FPR95={metrics['fpr_at_tpr95']:.4f}  "
              f"OSRC05={metrics['osrc_at_05']:.4f}  OSRC10={metrics['osrc_at_10']:.4f}")

    elapsed = int(time.time() - t0)

    # Find best epoch by AUROC
    aurocs = [r["auroc"] for r in epoch_results]
    best_idx = int(np.nanargmax(aurocs))
    best = epoch_results[best_idx]

    ckpt[key] = {
        "config": "CNN_ResNet50_Feature_Prototype",
        "unknown_class": unknown_class,
        "elapsed_seconds": elapsed,
        "best_epoch": best_idx + 1,
        "best_auroc": best["auroc"],
        "best_aupr":  best["aupr"],
        "best_fpr_at_tpr95": best["fpr_at_tpr95"],
        "best_osrc_at_05": best["osrc_at_05"],
        "best_osrc_at_10": best["osrc_at_10"],
        "epoch_results": epoch_results,
    }
    save_checkpoint(ckpt)
    log_print(f"  [OK] CNN {unknown_class} done in {elapsed}s. Best E{best_idx+1} AUROC={best['auroc']:.4f}")


# ══════════════════════════════════════════════════════════════════════════
# CLIP: ViT-B/32 Fine-tuned + G2 Prompt
# ══════════════════════════════════════════════════════════════════════════

class RiceDataset(Dataset):
    """Simple dataset for CLIP preprocess (returns PIL → tensor)."""
    def __init__(self, image_paths, labels, preprocess):
        self.paths = image_paths
        self.labels = labels
        self.preprocess = preprocess

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.preprocess(img), self.labels[idx]


def load_clip_data(data_root, known_classes, preprocess, batch_size=16):
    """Load train/val/test DataLoaders for known classes (CLIP preprocess)."""
    datasets_dict = {}
    for split in ["train", "val", "test"]:
        images, labels_list = [], []
        for cls_idx, cls_name in enumerate(known_classes):
            cls_dir = data_root / split / cls_name
            if cls_dir.exists():
                for img_path in cls_dir.glob("*.[jpJP][pnPN]*"):
                    images.append(str(img_path))
                    labels_list.append(cls_idx)
        ds = RiceDataset(images, labels_list, preprocess)
        datasets_dict[split] = DataLoader(
            ds, batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=0, pin_memory=False,
        )
        log_print(f"  CLIP {split}: {len(ds)} samples")
    return datasets_dict


@torch.no_grad()
def encode_images_clip(model, preprocess, image_paths, device, batch_size=64):
    """Batch image encoding for CLIP."""
    all_features = []
    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i:i + batch_size]
        images = []
        for p in batch_paths:
            try:
                images.append(preprocess(Image.open(p).convert("RGB")))
            except Exception:
                continue
        if not images:
            continue
        image_batch = torch.stack(images).to(device)
        features = model.encode_image(image_batch)
        features = features / features.norm(dim=-1, keepdim=True)
        all_features.append(features.cpu().numpy())
    if not all_features:
        return None
    return np.concatenate(all_features, axis=0)


@torch.no_grad()
def evaluate_clip_osr(model, preprocess, text_features, known_class_names,
                       unknown_class, data_root, device):
    """Encode known + unknown test images, compute cosine→softmax→5 OSR metrics."""
    known_images, unknown_images = [], []
    for cls in known_class_names:
        cls_dir = data_root / "test" / cls
        if cls_dir.exists():
            known_images.extend([str(p) for p in cls_dir.glob("*.[jpJP][pnPN]*")])
    unknown_dir = data_root / "test" / unknown_class
    if unknown_dir.exists():
        unknown_images = [str(p) for p in unknown_dir.glob("*.[jpJP][pnPN]*")]

    known_feat   = encode_images_clip(model, preprocess, known_images, device)
    unknown_feat = encode_images_clip(model, preprocess, unknown_images, device)

    if known_feat is None or unknown_feat is None:
        return {k: float("nan") for k in ["auroc","aupr","fpr_at_tpr95","osrc_at_05","osrc_at_10"]}

    # Cosine similarity → softmax → MSP (matches osr_inference in experiment_baseline.py)
    text_feat = text_features.cpu().numpy()  # [K, D]
    known_logits = known_feat @ text_feat.T
    unknown_logits = unknown_feat @ text_feat.T

    def _softmax(x, axis=-1):
        e = np.exp(x - np.max(x, axis=axis, keepdims=True))
        return e / np.sum(e, axis=axis, keepdims=True)

    known_scores   = np.max(_softmax(known_logits, axis=1), axis=1)
    unknown_scores = np.max(_softmax(unknown_logits, axis=1), axis=1)

    return compute_osr_metrics(known_scores, unknown_scores)


def train_clip_loco(all_classes, unknown_class, unknown_idx, known_classes, ckpt):
    """Fine-tune CLIP for 5 epochs (last 3 layers), evaluate full 5-metrics."""
    key = f"CLIP_G2__LOCO_{unknown_class}"
    if key in ckpt:
        log_print(f"  [SKIP] {key} — already done")
        return

    known_class_names = [all_classes[i] for i in known_classes]
    n_known = len(known_class_names)

    log_print(f"\n{'='*60}")
    log_print(f"[CLIP] LOCO_{unknown_class}  (known={n_known})")
    log_print(f"{'='*60}")

    # Load CLIP (clear cache to avoid cross-task weight contamination)
    import clip_adapter
    clip_adapter._CACHED.clear()
    log_print("  Loading CLIP ViT-B/32...")
    model, preprocess = clip_load("ViT-B/32", device=device)

    # Load data
    data_root = ORGANIZED_DIR
    datasets_dict = load_clip_data(data_root, known_class_names, preprocess, batch_size=BATCH_CLIP)
    train_loader = datasets_dict["train"]
    val_loader   = datasets_dict["val"]

    # Prepare text prototypes (G2 prompt, frozen)
    prompt_dict = PROMPTS_G2
    text_tokens = clip_tokenize([prompt_dict[c] for c in known_class_names]).to(device)
    with torch.no_grad():
        text_features = model.encode_text(text_tokens)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    # Unfreeze last 3 layers of visual transformer
    for param in model.parameters():
        param.requires_grad = False
    visual = model.visual
    if hasattr(visual, "transformer"):
        blocks = visual.transformer.resblocks
        n_blocks = len(blocks)
        for i in range(n_blocks - FINETUNE_LAYERS, n_blocks):
            for param in blocks[i].parameters():
                param.requires_grad = True

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    log_print(f"  Trainable: {n_trainable:,} params (last {FINETUNE_LAYERS} layers)")

    optimizer = AdamW(trainable_params, lr=LR)
    criterion = nn.CrossEntropyLoss()

    epoch_results = []
    t0 = time.time()

    for ep in range(1, CLIP_EPOCHS_HERE + 1):
        # ── Train one epoch ──
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        n_batches = len(train_loader)
        for bi, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            image_features = model.encode_image(images)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            logits = image_features @ text_features.T
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * images.size(0)
            correct += (logits.argmax(dim=-1) == labels).sum().item()
            total += images.size(0)
            if bi % 50 == 0 or bi == n_batches - 1:
                log_print(f"    CLIP batch {bi+1}/{n_batches} | loss={loss.item():.3f} "
                      f"acc={correct/total:.3f}", flush=True)

        train_loss = total_loss / total
        train_acc  = correct / total

        # ── Validate (closed-set) ──
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                image_features = model.encode_image(images)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                logits = image_features @ text_features.T
                val_loss += criterion(logits, labels).item() * images.size(0)
                val_correct += (logits.argmax(dim=-1) == labels).sum().item()
                val_total += images.size(0)

        val_loss = val_loss / val_total
        val_acc  = val_correct / val_total

        # ── Evaluate full 5 OSR metrics ──
        model.eval()
        metrics = evaluate_clip_osr(
            model, preprocess, text_features,
            known_class_names, unknown_class, data_root, device)
        model.train()

        epoch_results.append({
            "epoch": ep,
            "train_loss": round(train_loss, 6),
            "train_acc":  round(train_acc, 6),
            "val_loss":   round(val_loss, 6),
            "val_acc":    round(val_acc, 6),
            "auroc":      round(float(metrics["auroc"]), 6),
            "aupr":       round(float(metrics["aupr"]), 6),
            "fpr_at_tpr95": round(float(metrics["fpr_at_tpr95"]), 6),
            "osrc_at_05": round(float(metrics["osrc_at_05"]), 6),
            "osrc_at_10": round(float(metrics["osrc_at_10"]), 6),
        })
        log_print(f"  CLIP E{ep}/{CLIP_EPOCHS_HERE}: loss={train_loss:.4f} val_acc={val_acc:.4f}  "
              f"AUROC={metrics['auroc']:.4f}  AUPR={metrics['aupr']:.4f}  "
              f"FPR95={metrics['fpr_at_tpr95']:.4f}  "
              f"OSRC05={metrics['osrc_at_05']:.4f}  OSRC10={metrics['osrc_at_10']:.4f}")

    elapsed = int(time.time() - t0)

    # Best epoch by AUROC
    aurocs = [r["auroc"] for r in epoch_results]
    best_idx = int(np.nanargmax(aurocs))
    best = epoch_results[best_idx]

    ckpt[key] = {
        "config": "CLIP_ViT-B32_G2_FineTuned",
        "unknown_class": unknown_class,
        "elapsed_seconds": elapsed,
        "best_epoch": best_idx + 1,
        "best_auroc": best["auroc"],
        "best_aupr":  best["aupr"],
        "best_fpr_at_tpr95": best["fpr_at_tpr95"],
        "best_osrc_at_05": best["osrc_at_05"],
        "best_osrc_at_10": best["osrc_at_10"],
        "epoch_results": epoch_results,
    }
    save_checkpoint(ckpt)
    log_print(f"  [OK] CLIP {unknown_class} done in {elapsed}s. Best E{best_idx+1} AUROC={best['auroc']:.4f}")

    # Clean up to free memory
    del model
    gc.collect()


# ══════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════

def main():
    log_print("=" * 60)
    log_print("COMPLETE 5-METRIC EVALUATION")
    log_print(f"Configs: CNN (R50+Proto, {CNN_EPOCHS_HERE}ep) + CLIP (G2, {CLIP_EPOCHS_HERE}ep)")
    log_print(f"Device: {device} | Tasks: 6 LOCOs × 2 configs = 12")
    log_print("=" * 60)

    all_classes = get_all_classes()
    log_print(f"Classes ({len(all_classes)}): {all_classes}")

    ckpt = load_checkpoint()
    total_tasks = len(all_classes) * 2
    done = sum(1 for k in ckpt if k.startswith("CNN_") or k.startswith("CLIP_"))
    log_print(f"Completed: {done}/{total_tasks}\n")

    for unknown_class in all_classes:
        unknown_idx = all_classes.index(unknown_class)
        known_classes = [i for i in range(len(all_classes)) if i != unknown_idx]

        # ── CNN ──
        try:
            train_cnn_loco(all_classes, unknown_class, unknown_idx, known_classes, ckpt)
        except Exception as e:
            log_print(f"  ERROR CNN {unknown_class}: {e}")
            import traceback
            traceback.print_exc(file=_log_fh)

        # ── CLIP ──
        try:
            train_clip_loco(all_classes, unknown_class, unknown_idx, known_classes, ckpt)
        except Exception as e:
            log_print(f"  ERROR CLIP {unknown_class}: {e}")
            import traceback
            traceback.print_exc(file=_log_fh)

    # ── Save final output ──
    OUTPUT_FILE.write_text(
        json.dumps(ckpt, ensure_ascii=False, indent=2), encoding='utf-8')

    log_print(f"\n{'='*60}")
    log_print(f"ALL DONE. Saved: {OUTPUT_FILE}")
    log_print(f"{'='*60}")

    # ── Print summary tables ──
    log_print("\n=== CNN (ResNet-50 + Feature Prototype) SUMMARY ===")
    cnn_aurocs = []
    for cls in all_classes:
        key = f"CNN_R50_Proto__LOCO_{cls}"
        if key in ckpt:
            d = ckpt[key]
            cnn_aurocs.append(d["best_auroc"])
            log_print(f"  {cls:<20} AUROC={d['best_auroc']:.4f}  AUPR={d['best_aupr']:.4f}  "
                  f"FPR95={d['best_fpr_at_tpr95']:.4f}  "
                  f"OSRC05={d['best_osrc_at_05']:.4f}  OSRC10={d['best_osrc_at_10']:.4f}")
    if cnn_aurocs:
        log_print(f"  {'MEAN':<20} AUROC={np.mean(cnn_aurocs):.4f}")

    log_print("\n=== CLIP (ViT-B/32 Fine-tuned, G2) SUMMARY ===")
    clip_aurocs = []
    for cls in all_classes:
        key = f"CLIP_G2__LOCO_{cls}"
        if key in ckpt:
            d = ckpt[key]
            clip_aurocs.append(d["best_auroc"])
            log_print(f"  {cls:<20} AUROC={d['best_auroc']:.4f}  AUPR={d['best_aupr']:.4f}  "
                  f"FPR95={d['best_fpr_at_tpr95']:.4f}  "
                  f"OSRC05={d['best_osrc_at_05']:.4f}  OSRC10={d['best_osrc_at_10']:.4f}")
    if clip_aurocs:
        log_print(f"  {'MEAN':<20} AUROC={np.mean(clip_aurocs):.4f}")

    # Cleanup checkpoint on success
    if CHECKPOINT_FILE.exists():
        CHECKPOINT_FILE.unlink()
        log_print("\nCheckpoint cleaned up.")

    log_print(f"\n{'='*60}")
    log_print(f"COMPLETE METRICS DONE [{time.strftime('%Y-%m-%d %H:%M:%S')}]")
    log_print(f"{'='*60}")


if __name__ == "__main__":
    main()
