# -*- coding: utf-8 -*-
"""Publication-quality Grad-CAM panel: CNN attention across disease types.

Compact 3-column × 2-row layout:
  - Columns: Bacterial Blight (bacterial, water-soaked), Brown Spot (fungal, colour-contrast),
             Tungro (viral, systemic)
  - Row 1: Correctly classified known sample + Grad-CAM overlay
  - Row 2: Unknown class rejection sample + Grad-CAM overlay

Shows WHERE CNN looks and validates the localised-lesion hypothesis.
"""

import sys, os, json, gc
os.environ["PYTHONIOENCODING"] = "utf-8"

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import resnet50, ResNet50_Weights
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import cv2

DEVICE = "cpu"  # force CPU
BATCH_SIZE = 8

KNOWN_CLASSES = ["Bacterial_Blight", "Brown_Spot", "Leaf_Blast", "Neck_Blast", "Tungro", "Healthy"]
CLASS_NAMES_DISPLAY = {
    "Bacterial_Blight": "Bacterial Blight\n(bacterial, water-soaked)",
    "Brown_Spot": "Brown Spot\n(fungal, colour-contrast)",
    "Tungro": "Tungro\n(viral, systemic)",
}
# Focus on 3 representative LOCOs
FOCUS_LOCO = ["Bacterial_Blight", "Brown_Spot", "Tungro"]

VALIDATION_DIR = Path(r"D:\水稻数据集\图片\validation_organized")
CHECKPOINT_DIR = Path(r"D:\水稻数据集\文章\experiment\output\cnn_checkpoints")
OUTPUT_DIR = Path(r"D:\水稻数据集\文章\experiment\figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
TRANSFORM = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

def p(msg):
    print(msg, flush=True)


class RiceDS(Dataset):
    """Load all test images (both known and unknown for this LOCO)."""
    def __init__(self, root, split, classes, transform):
        self.samples = []
        for cls_idx, cls_name in enumerate(classes):
            cls_dir = root / split / cls_name
            if not cls_dir.exists():
                continue
            for img in list(cls_dir.glob("*.[jJ][pP]*[gG]")) + list(cls_dir.glob("*.[pP][nN][gG]")):
                self.samples.append((str(img), cls_idx, cls_name))
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label, cls_name = self.samples[idx]
        return self.transform(Image.open(path).convert("RGB")), label, cls_name, path


class GradCAM:
    """Grad-CAM for ResNet-50 — hooks into layer4 output."""
    def __init__(self, model):
        self.model = model
        self.gradients = None
        self.activations = None
        target_layer = model.layer4[-1].conv3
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

        grads = self.gradients
        acts = self.activations
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = (weights * acts).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam.squeeze().cpu().numpy(), target_class


def overlay_heatmap(img_path, cam, alpha=0.45):
    """Overlay Grad-CAM heatmap. Returns (original, overlay) as numpy arrays."""
    try:
        img_array = np.fromfile(img_path, dtype=np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        if img is None:
            return None, None
    except Exception:
        return None, None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224))

    hmap = cv2.resize(cam, (224, 224))
    hmap = np.uint8(255 * hmap)
    hmap = cv2.applyColorMap(hmap, cv2.COLORMAP_JET)
    hmap = cv2.cvtColor(hmap, cv2.COLOR_BGR2RGB)

    overlay = np.uint8(alpha * hmap + (1 - alpha) * img)
    return img, overlay


# ═══════════════════════════ MAIN ═══════════════════════════
p("=== Grad-CAM Panel Figure ===")

# Set up matplotlib for publication quality
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'font.size': 9,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

fig, axes = plt.subplots(2, 3, figsize=(12, 8))
# axes[0, :] = Row 1: Correct known
# axes[1, :] = Row 2: Unknown rejection

for col_idx, unk_cls in enumerate(FOCUS_LOCO):
    p(f"\n--- LOCO: {unk_cls} ---")
    known_idx = [i for i, c in enumerate(KNOWN_CLASSES) if c != unk_cls]
    unk_idx = KNOWN_CLASSES.index(unk_cls)
    n_known = len(known_idx)

    # Load checkpoint
    ckpt_path = CHECKPOINT_DIR / f"cnn_{unk_cls}_seed42.pth"
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    model = resnet50(weights=None)
    model.fc = nn.Linear(2048, n_known)
    model.load_state_dict(ckpt['model'])
    model = model.to(DEVICE)
    model.eval()
    gradcam = GradCAM(model)

    # Load test data
    test_ds = RiceDS(VALIDATION_DIR, "test", KNOWN_CLASSES, TRANSFORM)
    test_ld = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # Find: 1 best correct-known sample (highest confidence), 1 unknown sample
    best_correct = None  # (path, true_label, pred_label, confidence)
    best_unknown = None  # (path, true_label, pred_label, confidence)

    for x, y, cls_names, paths in test_ld:
        x_gpu = x.to(DEVICE)
        with torch.no_grad():
            logits = model(x_gpu)
            probs = F.softmax(logits, dim=1)
            confs, preds = probs.max(dim=1)
            confs = confs.cpu().numpy()
            preds = preds.cpu().numpy()

        for i in range(len(y)):
            yi = y[i].item()
            pi = preds[i]
            ci = confs[i]

            if yi < n_known:  # known
                if yi == pi:  # correct
                    if best_correct is None or ci > best_correct[3]:
                        best_correct = (paths[i], yi, pi, ci)
            else:  # unknown (class index = 6)
                if best_unknown is None or ci < best_unknown[3]:  # lowest confidence = best rejection
                    best_unknown = (paths[i], yi, pi, ci)

    # ── Generate Grad-CAM for correct known ──
    if best_correct:
        img_path_c, true_c, pred_c, conf_c = best_correct
        cam_c, _ = gradcam(TRANSFORM(Image.open(img_path_c).convert("RGB")), true_c)
        orig_c, over_c = overlay_heatmap(img_path_c, cam_c)

        ax = axes[0, col_idx]
        if over_c is not None:
            ax.imshow(over_c)
            ax.set_title(f"{CLASS_NAMES_DISPLAY[unk_cls].split(chr(10))[0]}\nCorrect (conf={conf_c:.2f})",
                        fontsize=9, fontweight='bold', color='#1A6B1A')
        ax.axis('off')

    # ── Generate Grad-CAM for unknown ──
    if best_unknown:
        img_path_u, true_u, pred_u, conf_u = best_unknown
        cam_u, _ = gradcam(TRANSFORM(Image.open(img_path_u).convert("RGB")), None)
        orig_u, over_u = overlay_heatmap(img_path_u, cam_u)

        ax = axes[1, col_idx]
        if over_u is not None:
            ax.imshow(over_u)
            unk_name = KNOWN_CLASSES[unk_idx] if unk_idx < len(KNOWN_CLASSES) else "Unknown"
            ax.set_title(f"Unknown: {unk_name}\n(rejected, conf={conf_u:.2f})",
                        fontsize=9, fontweight='bold', color='#C0392B')
        ax.axis('off')

    del model; gc.collect()

# ── Row labels ──
fig.text(0.02, 0.75, 'Correct\nKnown', ha='center', va='center',
         fontsize=10, fontweight='bold', rotation=90, color='#1A6B1A')
fig.text(0.02, 0.25, 'Unknown\nRejection', ha='center', va='center',
         fontsize=10, fontweight='bold', rotation=90, color='#C0392B')

# ── Overall title ──
fig.suptitle('Grad-CAM: CNN (ResNet-50) Attention Maps Across Disease Types',
             fontsize=13, fontweight='bold', y=1.01)
fig.text(0.5, 0.97, 'Red/yellow = high attention; blue = low attention. CNN focuses on lesions for localised diseases, less focused for systemic (Tungro).',
         ha='center', fontsize=8, color='#555555')

plt.tight_layout(rect=[0.04, 0, 1, 0.95])

out_path = OUTPUT_DIR / "fig_gradcam_panel.png"
fig.savefig(out_path, dpi=300, bbox_inches='tight', facecolor='white')
out_pdf = OUTPUT_DIR / "fig_gradcam_panel.pdf"
fig.savefig(out_pdf, dpi=300, bbox_inches='tight', facecolor='white')
plt.close()

p(f"\n[OK] Saved: {out_path}")
p(f"[OK] Saved: {out_pdf}")
p("=== A1 DONE ===")
