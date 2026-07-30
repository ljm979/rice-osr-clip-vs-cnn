# -*- coding: utf-8 -*-
"""P1: Train CNN with checkpoint saving + Grad-CAM visualization."""
import sys, os, json, gc
os.environ["PYTHONIOENCODING"] = "utf-8"

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
from torchvision import transforms
from torchvision.models import resnet50, ResNet50_Weights
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 8
EPOCHS = 5
LR = 1e-5

KNOWN_CLASSES = ["Bacterial_Blight", "Brown_Spot", "Leaf_Blast", "Neck_Blast", "Tungro", "Healthy"]
CLASS_NAMES_CN = {
    "Bacterial_Blight": "Bacterial Blight",
    "Brown_Spot": "Brown Spot",
    "Leaf_Blast": "Leaf Blast",
    "Neck_Blast": "Neck Blast",
    "Tungro": "Tungro",
    "Healthy": "Healthy",
}
VALIDATION_DIR = Path(r"D:\水稻数据集\图片\validation_organized")
OUTPUT_DIR = Path(r"D:\水稻数据集\文章\experiment\output")
CHECKPOINT_DIR = OUTPUT_DIR / "cnn_checkpoints"
GRADCAM_DIR = OUTPUT_DIR / "gradcam"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
GRADCAM_DIR.mkdir(parents=True, exist_ok=True)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
TRANSFORM = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

def p(msg):
    print(msg, flush=True)

p(f"Device: {DEVICE}")
if DEVICE == "cuda":
    p(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB)")


class RiceDS(Dataset):
    def __init__(self, root, split, known_idx, transform):
        self.samples = []
        for new_idx, orig_idx in enumerate(known_idx):
            cls_dir = root / split / KNOWN_CLASSES[orig_idx]
            if not cls_dir.exists():
                continue
            for img in list(cls_dir.glob("*.[jJ][pP]*[gG]")) + list(cls_dir.glob("*.[pP][nN][gG]")):
                self.samples.append((str(img), new_idx))
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        return self.transform(Image.open(path).convert("RGB")), label, path


class GradCAM:
    """Grad-CAM for ResNet-50 — hooks into layer4 output."""
    def __init__(self, model):
        self.model = model
        self.gradients = None
        self.activations = None
        target_layer = model.layer4[-1].conv3  # last conv of last block
        target_layer.register_forward_hook(self._forward_hook)
        target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, inp, out):
        self.activations = out.detach()

    def _backward_hook(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def __call__(self, x, target_class):
        self.model.zero_grad()
        x = x.to(DEVICE).unsqueeze(0).requires_grad_(True)
        logits = self.model(x)
        if target_class is None:
            target_class = logits.argmax(dim=1).item()
        score = logits[0, target_class]
        score.backward()

        grads = self.gradients  # [1, C, H, W]
        acts = self.activations  # [1, C, H, W]
        weights = grads.mean(dim=(2, 3), keepdim=True)  # [1, C, 1, 1]
        cam = (weights * acts).sum(dim=1, keepdim=True)  # [1, 1, H, W]
        cam = F.relu(cam)
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam.squeeze().cpu().numpy(), target_class


def overlay_heatmap(img_path, cam, alpha=0.5):
    """Overlay Grad-CAM heatmap on original image. Uses imdecode for Unicode path support."""
    # cv2.imread fails on Windows paths with non-ASCII chars; use imdecode instead
    try:
        img_array = np.fromfile(img_path, dtype=np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        if img is None:
            return None
    except Exception:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224))

    hmap = cv2.resize(cam, (224, 224))
    hmap = np.uint8(255 * hmap)
    hmap = cv2.applyColorMap(hmap, cv2.COLORMAP_JET)
    hmap = cv2.cvtColor(hmap, cv2.COLOR_BGR2RGB)

    overlay = np.uint8(alpha * hmap + (1 - alpha) * img)
    return img, overlay


def train_one_loco(unknown_class, seed):
    """Train CNN for one LOCO split, save checkpoints, return model + data."""
    known_idx = [i for i, c in enumerate(KNOWN_CLASSES) if c != unknown_class]
    unk_idx = KNOWN_CLASSES.index(unknown_class)
    n_known = len(known_idx)

    torch.manual_seed(seed)
    np.random.seed(seed)

    train_ds = RiceDS(VALIDATION_DIR, "train", known_idx, TRANSFORM)
    test_ds = RiceDS(VALIDATION_DIR, "test", list(range(len(KNOWN_CLASSES))), TRANSFORM)
    train_ld = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    test_ld = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    p(f"  Train: {len(train_ds)}, Test: {len(test_ds)}")

    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(2048, n_known)
    model = model.to(DEVICE)
    opt = AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    crit = nn.CrossEntropyLoss()

    best_auroc = 0.0
    best_epoch = 0
    ckpt_path = CHECKPOINT_DIR / f"cnn_{unknown_class}_seed{seed}.pth"

    for ep in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for x, y, _ in train_ld:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            total_loss += loss.item()

        # Quick OSR eval
        model.eval()
        t_feats, t_labels = extract_feat(model, train_ld)
        v_feats, v_labels = extract_feat(model, test_ld)

        protos = {}
        for c in range(n_known):
            mask = t_labels == c
            if mask.sum() > 0:
                pv = t_feats[mask].mean(axis=0)
                protos[c] = pv / (np.linalg.norm(pv) + 1e-8)

        v_norm = v_feats / (np.linalg.norm(v_feats, axis=1, keepdims=True) + 1e-8)
        scores = np.max(np.stack([np.dot(v_norm, p) for p in protos.values()], axis=1), axis=1)
        s_k = scores[np.isin(v_labels, list(range(n_known)))]
        s_u = scores[v_labels == unk_idx]

        from osr_metrics import compute_osr_metrics
        m = compute_osr_metrics(s_k, s_u)
        auroc = m['auroc']

        p(f"    E{ep}: loss={total_loss/len(train_ld):.4f} AUROC={auroc:.4f}")

        if auroc > best_auroc:
            best_auroc = auroc
            best_epoch = ep
            torch.save({'model': model.state_dict(), 'epoch': ep, 'auroc': auroc, 'seed': seed,
                        'unknown_class': unknown_class, 'known_idx': known_idx}, ckpt_path)

    p(f"    Best: E{best_epoch} AUROC={best_auroc:.4f} -> {ckpt_path.name}")
    return ckpt_path, test_ld, train_ld


def extract_feat(model, loader):
    model.eval()
    feats, labels = [], []
    with torch.no_grad():
        for x, y, _ in loader:
            x = x.to(DEVICE)
            feat = model.conv1(x); feat = model.bn1(feat); feat = model.relu(feat)
            feat = model.maxpool(feat)
            feat = model.layer1(feat); feat = model.layer2(feat)
            feat = model.layer3(feat); feat = model.layer4(feat)
            feat = model.avgpool(feat).squeeze(-1).squeeze(-1)
            feats.append(feat.cpu().numpy())
            labels.append(y.numpy())
    return np.concatenate(feats), np.concatenate(labels)


def generate_gradcam(ckpt_path, test_ld, unknown_class):
    """Load checkpoint and generate Grad-CAM for selected samples."""
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    known_idx = ckpt['known_idx']
    n_known = len(known_idx)
    unk_idx = KNOWN_CLASSES.index(unknown_class)

    model = resnet50(weights=None)
    model.fc = nn.Linear(2048, n_known)
    model.load_state_dict(ckpt['model'])
    model = model.to(DEVICE)
    model.eval()

    gradcam = GradCAM(model)

    # Collect: 1 correct known, 1 wrong known, 1 unknown per class
    samples = {c: {'correct': [], 'wrong': []} for c in range(n_known)}
    samples['unknown'] = []

    for x, y, paths in test_ld:
        x_gpu = x.to(DEVICE)
        with torch.no_grad():
            logits = model(x_gpu)
            preds = logits.argmax(dim=1).cpu().numpy()

        for i in range(len(y)):
            yi = y[i].item()
            pi = preds[i]
            if yi < n_known:  # known class
                if yi == pi and len(samples[yi]['correct']) < 1:
                    samples[yi]['correct'].append((paths[i], yi, pi))
                elif yi != pi and len(samples[yi]['wrong']) < 1:
                    samples[yi]['wrong'].append((paths[i], yi, pi))
            else:  # unknown
                if len(samples['unknown']) < 3:
                    samples['unknown'].append((paths[i], yi, pi))

    # Generate Grad-CAM figures
    fig_rows = []
    fig, axes = plt.subplots(7, 3, figsize=(12, 21))
    row = 0

    for c in range(n_known):
        for col, (samples_list, label) in enumerate([
            (samples[c]['correct'], 'Correct'),
            (samples[c]['wrong'], 'Wrong'),
        ]):
            if samples_list:
                img_path, true_lbl, pred_lbl = samples_list[0]
                cam, _ = gradcam(TRANSFORM(Image.open(img_path).convert("RGB")), true_lbl)
                orig, over = overlay_heatmap(img_path, cam)
                if over is not None:
                    axes[row, col].imshow(over)
                    axes[row, col].set_title(f"{CLASS_NAMES_CN[KNOWN_CLASSES[c]]}\n{label}", fontsize=9)
                    axes[row, col].axis('off')
        # Unknown column
        if c < 3 and c < len(samples['unknown']):
            img_path, true_lbl, pred_lbl = samples['unknown'][c]
            cam, _ = gradcam(TRANSFORM(Image.open(img_path).convert("RGB")), None)
            orig, over = overlay_heatmap(img_path, cam)
            if over is not None:
                axes[row, 2].imshow(over)
                axes[row, 2].set_title(f"Unknown ({CLASS_NAMES_CN[unknown_class]})", fontsize=9)
                axes[row, 2].axis('off')
        row += 1

    # Last row: more unknown or empty
    for r in range(row, 7):
        for c in range(3):
            axes[r, c].axis('off')

    fig.suptitle(f"Grad-CAM: CNN ResNet-50, Unknown={CLASS_NAMES_CN[unknown_class]}", fontsize=13, fontweight='bold')
    plt.tight_layout()
    out_path = GRADCAM_DIR / f"gradcam_{unknown_class}.png"
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close()
    p(f"  [OK] {out_path}")
    return out_path


# ═══════════════════════════ MAIN ═══════════════════════════
p("=== P1: Grad-CAM CNN Training + Visualization ===")

all_results = {}
for unk_cls in KNOWN_CLASSES:
    p(f"\n--- LOCO: {unk_cls} as Unknown ---")
    ckpt_path = CHECKPOINT_DIR / f"cnn_{unk_cls}_seed42.pth"
    if ckpt_path.exists():
        p(f"  [SKIP] Checkpoint exists: {ckpt_path.name}")
    else:
        ckpt_path, test_ld, train_ld = train_one_loco(unk_cls, seed=42)
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    # Build test_ld from checkpoint info
    ckpt_data = torch.load(ckpt_path, map_location=DEVICE)
    known_idx = ckpt_data['known_idx']
    test_ds = RiceDS(VALIDATION_DIR, "test", list(range(len(KNOWN_CLASSES))), TRANSFORM)
    test_ld = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    grad_path = generate_gradcam(ckpt_path, test_ld, unk_cls)
    all_results[unk_cls] = {"checkpoint": str(ckpt_path), "gradcam": str(grad_path)}
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

# Save summary
with open(OUTPUT_DIR / "gradcam_results.json", "w", encoding="utf-8") as f:
    json.dump(all_results, f, indent=2, ensure_ascii=False)
p(f"\n=== P1 DONE: {len(all_results)} Grad-CAM figures saved to {GRADCAM_DIR} ===")
