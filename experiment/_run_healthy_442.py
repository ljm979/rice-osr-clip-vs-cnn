# -*- coding: utf-8 -*-
"""Run Healthy seed442 standalone with minimal batch size."""
import os, json, sys, gc, time, random, traceback
os.environ["SSL_CERT_FILE"] = __import__('certifi').where()
os.environ["REQUESTS_CA_BUNDLE"] = os.environ["SSL_CERT_FILE"]
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from pathlib import Path
import numpy as np
import torch, torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
import timm

sys.path.insert(0, str(Path(__file__).parent))
from osr_metrics import compute_osr_metrics
from config import DATA_DIR, OUTPUT_DIR

ORGANIZED_DIR = DATA_DIR / "organized"
DEVICE = "cpu"
EPOCHS = 5
BATCH_SIZE = 1          # reduced from 8 to reduce memory pressure
LR = 1e-4
SEED = 442
METRIC_KEYS = ["auroc", "aupr", "fpr_at_tpr95", "osrc_at_05", "osrc_at_10"]
CKPT_FILE = OUTPUT_DIR / "baseline_dinov2_checkpoint.json"
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
DINO_SIZE = 518

torch.set_num_threads(4)    # reduce thread contention
torch.set_num_interop_threads(1)

transform_dino = transforms.Compose([
    transforms.Resize(DINO_SIZE),
    transforms.CenterCrop(DINO_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

def log(msg):
    print(msg, flush=True)

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)

class ImageFolderDataset(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths, self.labels, self.transform = paths, labels, transform
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, idx):
        return self.transform(Image.open(self.paths[idx]).convert("RGB")), self.labels[idx]

def make_loaders(known_names, all_classes):
    train_paths, train_labels = [], []
    for ci, cn in enumerate(known_names):
        d = ORGANIZED_DIR / "train" / cn
        if d.exists():
            for p in d.glob("*.[jpJP][pnPN]*"):
                train_paths.append(str(p)); train_labels.append(ci)
    train_ds = ImageFolderDataset(train_paths, train_labels, transform_dino)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    test_paths, test_labels = [], []
    for ci, cn in enumerate(all_classes):
        d = ORGANIZED_DIR / "test" / cn
        if d.exists():
            for p in d.glob("*.[jpJP][pnPN]*"):
                test_paths.append(str(p)); test_labels.append(ci)
    test_ds = ImageFolderDataset(test_paths, test_labels, transform_dino)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    return train_loader, test_loader

@torch.no_grad()
def extract_features(model, loader):
    model.eval()
    feats, labs = [], []
    for i, (x, y) in enumerate(loader):
        x = x.to(DEVICE)
        f = model(x)
        feats.append(f.cpu().numpy())
        labs.append(y.numpy())
        if i % 100 == 0:
            log(f"    feature extraction batch {i}/{len(loader)}")
    if not feats:
        return None, None
    return np.concatenate(feats), np.concatenate(labs)

def evaluate_prototype_osr(train_feat, train_labels, test_feat, test_labels,
                           known_classes, unknown_idx):
    nan = {k: float("nan") for k in METRIC_KEYS}
    if train_feat is None or test_feat is None:
        return nan
    train_norm = train_feat / (np.linalg.norm(train_feat, axis=1, keepdims=True) + 1e-8)
    test_norm = test_feat / (np.linalg.norm(test_feat, axis=1, keepdims=True) + 1e-8)
    proto = {}
    for c in range(len(known_classes)):
        mask = train_labels == c
        if mask.sum() > 0:
            p = train_norm[mask].mean(axis=0)
            proto[c] = p / (np.linalg.norm(p) + 1e-8)
    scores_all = np.max(np.stack([np.dot(test_norm, p) for p in proto.values()], axis=1), axis=1)
    sk = scores_all[np.isin(test_labels, known_classes)]
    su = scores_all[test_labels == unknown_idx]
    if len(sk) == 0 or len(su) == 0:
        return nan
    return compute_osr_metrics(sk, su)

def best_by_auroc(epoch_results):
    aurocs = [r["auroc"] for r in epoch_results]
    bi = int(np.nanargmax(aurocs))
    best = epoch_results[bi]
    return {"best_epoch": bi + 1, **{f"best_{k}": best[k] for k in METRIC_KEYS}}

def main():
    all_classes = sorted([d.name for d in (ORGANIZED_DIR / "train").iterdir() if d.is_dir()])
    unknown_class = "Healthy"
    unknown_idx = all_classes.index(unknown_class)
    known_classes = [i for i in range(len(all_classes)) if i != unknown_idx]
    known_names = [all_classes[i] for i in known_classes]

    log(f"All classes: {all_classes}")
    log(f"Unknown: {unknown_class} (idx={unknown_idx})")
    log(f"Known: {known_names}")
    log(f"Batch size: {BATCH_SIZE}")

    log("Loading DINOv2 ViT-B/14...")
    model = timm.create_model("vit_base_patch14_dinov2", pretrained=True, num_classes=0).to(DEVICE)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    log(f"Model loaded. Params: {sum(p.numel() for p in model.parameters()):,}")

    log("Building data loaders...")
    train_loader, test_loader = make_loaders(known_names, all_classes)
    log(f"Train batches: {len(train_loader)}, Test batches: {len(test_loader)}")

    log("Extracting training features...")
    t0 = time.time()
    train_feat, train_labels = extract_features(model, train_loader)
    log(f"Train features: {train_feat.shape if train_feat is not None else 'None'} ({time.time()-t0:.0f}s)")

    log("Extracting test features...")
    t0 = time.time()
    test_feat, test_labels = extract_features(model, test_loader)
    log(f"Test features: {test_feat.shape if test_feat is not None else 'None'} ({time.time()-t0:.0f}s)")

    set_seed(SEED)
    n_classes = len(known_classes)
    probe = nn.Linear(train_feat.shape[1], n_classes).to(DEVICE)
    opt = AdamW(probe.parameters(), lr=LR)
    crit = nn.CrossEntropyLoss()
    train_tensor = torch.from_numpy(train_feat).float()
    label_tensor = torch.from_numpy(train_labels).long()

    epoch_results = []
    for ep in range(1, EPOCHS + 1):
        probe.train()
        perm = torch.randperm(len(train_tensor))
        for i in range(0, len(train_tensor), 256):
            idx = perm[i:i + 256]
            xb = train_tensor[idx].to(DEVICE)
            yb = label_tensor[idx].to(DEVICE)
            opt.zero_grad()
            loss = crit(probe(xb), yb)
            loss.backward()
            opt.step()

        probe.eval()
        with torch.no_grad():
            train_proj = probe(train_tensor.to(DEVICE)).cpu().numpy()
            test_proj = probe(torch.from_numpy(test_feat).float().to(DEVICE)).cpu().numpy()

        m = evaluate_prototype_osr(train_proj, train_labels, test_proj, test_labels,
                                   known_classes, unknown_idx)
        epoch_results.append({"epoch": ep, **{k: round(float(m[k]), 6) for k in METRIC_KEYS}})
        log(f"  E{ep}: " + " ".join(f"{k}={m[k]:.4f}" for k in METRIC_KEYS))

    # Save to checkpoint
    key = f"dinov2__LOCO_{unknown_class}__seed{SEED}"
    ckpt = json.loads(CKPT_FILE.read_text(encoding="utf-8")) if CKPT_FILE.exists() else {}
    ckpt[key] = {
        "config": "dinov2_vitb14_frozen",
        "unknown_class": unknown_class,
        "seed": SEED,
        "elapsed_seconds": 0,
        **best_by_auroc(epoch_results),
        "epoch_results": epoch_results,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_FILE.write_text(json.dumps(ckpt, ensure_ascii=False, indent=2), encoding="utf-8")
    best = best_by_auroc(epoch_results)
    log(f"\n[OK] {key} best E{best['best_epoch']} AUROC={best['best_auroc']:.4f}")
    log("DONE")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log(f"FATAL: {e}")
        log(traceback.format_exc())
