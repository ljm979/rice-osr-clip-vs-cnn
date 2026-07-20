# -*- coding: utf-8 -*-
"""CNN OSR Baselines: ResNet-50 + EfficientNet-B0 with SoftMax MSP and Feature Prototype

Trains one CNN per (backbone, LOCO, repeat) and evaluates with both OSR methods.
Checkpoint-based resume: survives crashes, re-runs only incomplete tasks.
"""
import sys, os, json, time, gc, copy

os.environ["PYTHONIOENCODING"] = "utf-8"
LOG_FILE = os.path.join(os.path.dirname(__file__), "..", "experiment_log.txt")
sys.stdout = open(LOG_FILE, "a", encoding="utf-8", buffering=1)
sys.stderr = sys.stdout

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
from torchvision import transforms
from torchvision.models import resnet50, ResNet50_Weights, efficientnet_b0, EfficientNet_B0_Weights
from PIL import Image
from pathlib import Path
from tqdm import tqdm

from config import *
from osr_metrics import compute_osr_metrics

# ── CNN-specific constants ──────────────────────────────────────────────
CHECKPOINT_FILE = OUTPUT_DIR / "cnn_repeats_checkpoint.json"
OUT_FILE = OUTPUT_DIR / "cnn_results_repeats.json"

# Backbone definitions
BACKBONE_CONFIGS = {
    "ResNet50": {
        "feature_dim": 2048,
        "build": lambda: resnet50(weights=ResNet50_Weights.IMAGENET1K_V2),
    },
    "EfficientNetB0": {
        "feature_dim": 1280,
        "build": lambda: efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT),
    },
}

OSR_METHODS = ["SoftMax_MSP", "Feature_Prototype"]

# ImageNet normalization (same for both backbones)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

PREPROCESS = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


# ══════════════════════════════════════════════════════════════════════════
# Dataset & Data Loading
# ══════════════════════════════════════════════════════════════════════════

class RiceDataset(Dataset):
    def __init__(self, image_paths, labels, preprocess):
        self.paths = image_paths
        self.labels = labels
        self.preprocess = preprocess

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.preprocess(img), self.labels[idx]


def load_data(data_root, known_classes, batch_size=CNN_BATCH_SIZE):
    """Load train/val/test DataLoaders for known classes only."""
    datasets = {}
    for split in ["train", "val", "test"]:
        images, labels = [], []
        for cls_idx, cls_name in enumerate(known_classes):
            cls_dir = data_root / split / cls_name
            if cls_dir.exists():
                for img_path in cls_dir.glob("*.[jpJP][pnPN]*"):
                    images.append(str(img_path))
                    labels.append(cls_idx)
        ds = RiceDataset(images, labels, PREPROCESS)
        datasets[split] = DataLoader(
            ds, batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=0, pin_memory=False,
        )
        print(f"  {split}: {len(ds)} samples")
    return datasets


# ══════════════════════════════════════════════════════════════════════════
# Model Building
# ══════════════════════════════════════════════════════════════════════════

def build_model(backbone_name, num_classes):
    """Create pretrained CNN with classifier head replaced for K known classes."""
    cfg = BACKBONE_CONFIGS[backbone_name]
    model = cfg["build"]()
    feat_dim = cfg["feature_dim"]

    if backbone_name == "ResNet50":
        model.fc = nn.Linear(feat_dim, num_classes)
    elif backbone_name == "EfficientNetB0":
        # classifier is Sequential(Dropout, Linear)
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.2, inplace=True),
            nn.Linear(feat_dim, num_classes),
        )
    return model


# ══════════════════════════════════════════════════════════════════════════
# Feature Extraction (for Prototype method)
# ══════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def extract_features(model, loader, device="cpu"):
    """Extract avgpool features and labels for a full DataLoader via hook."""
    features_list = []
    labels_list = []

    def hook_fn(module, input, output):
        # avgpool output: [B, D, 1, 1] → flatten to [B, D]
        features_list.append(output.flatten(1).cpu())

    handle = model.avgpool.register_forward_hook(hook_fn)
    model.eval()

    try:
        for images, labels in loader:
            images = images.to(device)
            _ = model(images)  # forward pass triggers hook
            labels_list.append(labels)
    finally:
        handle.remove()

    if not features_list:
        return None, None
    features = torch.cat(features_list, dim=0)       # [N, D]
    labels = torch.cat(labels_list, dim=0)            # [N]
    return features, labels


def compute_prototypes(features, labels, num_classes):
    """Compute L2-normalized class centroids from features and integer labels."""
    prototypes = []
    for c in range(num_classes):
        mask = (labels == c)
        if mask.sum() > 0:
            proto = features[mask].mean(dim=0)
        else:
            proto = torch.zeros(features.size(1))
        prototypes.append(proto)
    prototypes = torch.stack(prototypes, dim=0)       # [K, D]
    prototypes = F.normalize(prototypes, dim=-1)       # L2 normalize
    return prototypes


# ══════════════════════════════════════════════════════════════════════════
# Training Helpers
# ══════════════════════════════════════════════════════════════════════════

def train_one_epoch(model, train_loader, optimizer, criterion, device, epoch, total_epochs):
    model.train()
    total_loss, correct, total = 0, 0, 0
    pbar = tqdm(train_loader, desc=f"  E{epoch}/{total_epochs} Train", leave=False)
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        correct += (logits.argmax(dim=-1) == labels).sum().item()
        total += images.size(0)
        pbar.set_postfix({"loss": f"{loss.item():.3f}", "acc": f"{correct/total:.3f}"})
    return total_loss / total, correct / total


@torch.no_grad()
def validate_closed_set(model, val_loader, criterion, device):
    model.eval()
    val_loss, val_correct, val_total = 0, 0, 0
    for images, labels in val_loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        val_loss += criterion(logits, labels).item() * images.size(0)
        val_correct += (logits.argmax(dim=-1) == labels).sum().item()
        val_total += images.size(0)
    return val_loss / val_total, val_correct / val_total


# ══════════════════════════════════════════════════════════════════════════
# OSR Evaluation
# ══════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def evaluate_osr_msp(model, test_loader, unknown_loader, device):
    """SoftMax MSP: max(softmax(logits)) as OSR score."""
    model.eval()

    def get_scores(loader):
        all_scores = []
        for images, _ in loader:
            images = images.to(device)
            logits = model(images)
            probs = F.softmax(logits, dim=-1)
            all_scores.append(probs.max(dim=-1).values.cpu().numpy())
        return np.concatenate(all_scores) if all_scores else np.array([])

    scores_known = get_scores(test_loader)
    scores_unknown = get_scores(unknown_loader)

    if len(scores_known) == 0 or len(scores_unknown) == 0:
        return {"auroc": float("nan")}
    return compute_osr_metrics(scores_known, scores_unknown)


@torch.no_grad()
def evaluate_osr_prototype(model, test_loader, unknown_loader,
                           train_loader, num_classes, device):
    """Feature Prototype: cosine similarity to training-set class centroids."""
    model.eval()

    # 1. Extract training features → prototypes
    train_feat, train_labels = extract_features(model, train_loader, device)
    if train_feat is None:
        return {"auroc": float("nan")}
    prototypes = compute_prototypes(train_feat, train_labels, num_classes).to(device)

    # 2. Extract test features & compute cosine similarity
    def get_scores(loader):
        feats, _ = extract_features(model, loader, device)
        if feats is None or len(feats) == 0:
            return np.array([])
        feats = F.normalize(feats.to(device), dim=-1)
        cos_sim = feats @ prototypes.T           # [N, K]
        return cos_sim.max(dim=-1).values.cpu().numpy()

    scores_known = get_scores(test_loader)
    scores_unknown = get_scores(unknown_loader)

    if len(scores_known) == 0 or len(scores_unknown) == 0:
        return {"auroc": float("nan")}
    return compute_osr_metrics(scores_known, scores_unknown)


# ══════════════════════════════════════════════════════════════════════════
# Core: Train + Evaluate one (backbone, LOCO, repeat)
# ══════════════════════════════════════════════════════════════════════════

def train_and_evaluate(backbone_name, known_classes, unknown_class, data_root,
                       device, repeat_seed):
    """Train CNN for one (backbone, LOCO, repeat). Evaluate ALL methods per epoch."""
    num_classes = len(known_classes)
    torch.manual_seed(repeat_seed)
    np.random.seed(repeat_seed)

    print(f"Building {backbone_name} ({num_classes} known classes)...")
    model = build_model(backbone_name, num_classes).to(device)

    print("Loading data...")
    datasets = load_data(data_root, known_classes, batch_size=CNN_BATCH_SIZE)
    train_loader, val_loader, test_loader = datasets["train"], datasets["val"], datasets["test"]

    # ── Unknown-class test loader ──
    unknown_images = []
    unknown_dir = data_root / "test" / unknown_class
    if unknown_dir.exists():
        unknown_images = [str(p) for p in unknown_dir.glob("*.[jpJP][pnPN]*")]
    print(f"  Unknown ({unknown_class}): {len(unknown_images)} test images")
    unknown_ds = RiceDataset(unknown_images, [0]*len(unknown_images), PREPROCESS)
    unknown_loader = DataLoader(unknown_ds, batch_size=CNN_BATCH_SIZE, num_workers=0)

    optimizer = AdamW(model.parameters(), lr=CNN_LR)
    criterion = nn.CrossEntropyLoss()

    # ── Training ──
    epoch_checkpoints = []
    epoch_info = []
    t0 = time.time()

    for epoch in range(CNN_EPOCHS):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device,
            epoch + 1, CNN_EPOCHS,
        )
        val_loss, val_acc = validate_closed_set(model, val_loader, criterion, device)
        print(f"  E{epoch+1}: train_loss={train_loss:.4f} train_acc={train_acc:.4f}  "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")
        epoch_checkpoints.append(copy.deepcopy(model.state_dict()))
        epoch_info.append({
            "epoch": epoch + 1,
            "train_loss": train_loss, "train_acc": train_acc,
            "val_loss": val_loss, "val_acc": val_acc,
        })

    ft_time = time.time() - t0
    print(f"Training done in {ft_time:.0f}s")

    # ── Per-epoch OSR evaluation for ALL methods ──
    method_results = {m: {"epoch_aurocs": [], "epoch_metrics": []} for m in OSR_METHODS}

    for ep, ckpt_state in enumerate(epoch_checkpoints):
        model.load_state_dict(ckpt_state)
        model.eval()

        for method in OSR_METHODS:
            eval_seed = repeat_seed + ep
            np.random.seed(eval_seed)

            if method == "SoftMax_MSP":
                metrics = evaluate_osr_msp(model, test_loader, unknown_loader, device)
            elif method == "Feature_Prototype":
                metrics = evaluate_osr_prototype(
                    model, test_loader, unknown_loader,
                    train_loader, num_classes, device,
                )

            auroc = metrics.get("auroc", float("nan"))
            auroc_str = f"{auroc:.4f}" if not np.isnan(auroc) else "NAN"
            print(f"  {method} E{ep+1}: AUROC={auroc_str}")
            method_results[method]["epoch_aurocs"].append(float(auroc))
            method_results[method]["epoch_metrics"].append(metrics)

    # ── Build output dict (one entry per method) ──
    output = {}
    for method in OSR_METHODS:
        epoch_aurocs = method_results[method]["epoch_aurocs"]
        if all(np.isnan(a) for a in epoch_aurocs):
            best_epoch, best_auroc = 1, float("nan")
        else:
            best_epoch = int(np.nanargmax(epoch_aurocs) + 1)
            best_auroc = float(epoch_aurocs[best_epoch - 1])
        output[method] = {
            "best_auroc": best_auroc,
            "best_epoch": best_epoch,
            "last_epoch_auroc": float(epoch_aurocs[-1]),
            "epoch_aurocs": [float(x) for x in epoch_aurocs],
            "epoch_val_acc": [e["val_acc"] for e in epoch_info],
        }
        print(f"  {method} Best: E{best_epoch} AUROC={best_auroc:.4f}")

    return output


# ══════════════════════════════════════════════════════════════════════════
# Checkpoint Management
# ══════════════════════════════════════════════════════════════════════════

def load_checkpoint():
    if CHECKPOINT_FILE.exists():
        with open(CHECKPOINT_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def save_checkpoint(ckpt):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(CHECKPOINT_FILE, "w", encoding="utf-8") as f:
        json.dump(ckpt, f, ensure_ascii=False, indent=2)


# ══════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════

def main():
    print(f"\n{'='*60}")
    print(f"=== CNN OSR Experiment [{time.strftime('%Y-%m-%d %H:%M:%S')}] ===")
    print(f"Backbones: {CNN_BACKBONES}")
    print(f"Methods:   {OSR_METHODS}")
    print(f"Repeats:   {CNN_NUM_REPEATS}")
    print(f"{'='*60}")

    device = "cpu"  # Force CPU: RTX 5060 Blackwell sm_120 not yet stable for training
    print(f"GPU: {torch.cuda.get_device_name(0)} (available but using CPU for stability)")
    # device = "cuda" if torch.cuda.is_available() else "cpu"
    data_root = DATA_DIR / "organized"

    ckpt = load_checkpoint()

    # ── Build task list ──
    tasks = []
    for held_out in KNOWN_CLASSES:
        known = [c for c in KNOWN_CLASSES if c != held_out]
        loco = {"name": f"LOCO_{held_out}", "known": known, "unknown": held_out}
        for backbone in CNN_BACKBONES:
            for r in range(CNN_NUM_REPEATS):
                key = f"{loco['name']}__{backbone}__R{r}"
                if key not in ckpt:
                    tasks.append((loco, backbone, r))

    total = len(tasks)
    print(f"\nTasks: {total} remaining / {6 * len(CNN_BACKBONES) * CNN_NUM_REPEATS} total")
    if total == 0:
        print("All tasks complete!")
    else:
        for i, (loco, backbone, r) in enumerate(tasks[:10]):
            marker = f" ... and {total - 10} more" if i == 9 and total > 10 else ""
            print(f"  [{i+1}] {loco['name']} {backbone} R{r}{marker}")
            if i >= 9:
                break
    print()

    for task_idx, (loco, backbone_name, repeat_idx) in enumerate(tasks):
        name = loco["name"]
        repeat_seed = RANDOM_SEED + repeat_idx * 100

        print(f"\n{'='*60}")
        print(f"[{task_idx+1}/{total}] {name} {backbone_name} R{repeat_idx} (seed={repeat_seed})")
        print(f"{'='*60}")

        try:
            results = train_and_evaluate(
                backbone_name, loco["known"], loco["unknown"],
                data_root, device, repeat_seed,
            )
        except Exception as e:
            print(f"ERROR: {e}")
            import traceback
            traceback.print_exc()
            print("Skipping this task, will retry on next run.")
            continue

        key = f"{name}__{backbone_name}__R{repeat_idx}"
        ckpt[key] = results
        save_checkpoint(ckpt)

        gc.collect()

        print(f"\n[{task_idx+1}/{total}] Done: {name} {backbone_name} R{repeat_idx}")

    # ── Aggregate results across repeats ──
    print(f"\n{'='*60}")
    print("Aggregating results across repeats...")
    print(f"{'='*60}")

    aggregated = {}
    for held_out in KNOWN_CLASSES:
        loco_key = f"LOCO_{held_out}"
        aggregated[loco_key] = {}

        for backbone in CNN_BACKBONES:
            for method in OSR_METHODS:
                config_name = f"{backbone}__{method}"
                best_aurocs = []
                best_epochs = []

                for r in range(CNN_NUM_REPEATS):
                    key = f"{loco_key}__{backbone}__R{r}"
                    if key in ckpt and method in ckpt[key]:
                        best_aurocs.append(ckpt[key][method]["best_auroc"])
                        best_epochs.append(ckpt[key][method]["best_epoch"])

                if best_aurocs:
                    aurocs = [a for a in best_aurocs if not np.isnan(a)]
                    if aurocs:
                        aggregated[loco_key][config_name] = {
                            "best_auroc_mean": float(np.mean(aurocs)),
                            "best_auroc_std": float(np.std(aurocs, ddof=1)) if len(aurocs) > 1 else 0.0,
                            "best_aurocs": best_aurocs,
                            "best_epochs": best_epochs,
                        }
                    else:
                        aggregated[loco_key][config_name] = {
                            "best_auroc_mean": float("nan"),
                            "best_auroc_std": float("nan"),
                            "best_aurocs": best_aurocs,
                            "best_epochs": best_epochs,
                        }

    # ── Print summary ──
    print()
    for loco_key in sorted(aggregated.keys()):
        print(f"\n  {loco_key}:")
        for config_name in sorted(aggregated[loco_key].keys()):
            d = aggregated[loco_key][config_name]
            aurocs_str = ", ".join(
                f"{v:.4f}" if not np.isnan(v) else "NAN"
                for v in d["best_aurocs"]
            )
            print(f"    {config_name}: {d['best_auroc_mean']:.4f}±{d['best_auroc_std']:.4f}  [{aurocs_str}]")

    # ── Save ──
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(aggregated, f, ensure_ascii=False, indent=2)
    print(f"\nSaved: {OUT_FILE}")

    # ── Cleanup checkpoint ──
    if CHECKPOINT_FILE.exists():
        CHECKPOINT_FILE.unlink()
        print("Checkpoint cleaned up.")

    print(f"\n=== CNN OSR EXPERIMENT DONE [{time.strftime('%Y-%m-%d %H:%M:%S')}] ===")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
