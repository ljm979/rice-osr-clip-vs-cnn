# -*- coding: utf-8 -*-
"""UMAP enhancements: cross-dataset overlay + SVM colour ablation.
Fixed: Kaggle-extra paths and class names."""

import sys, os, gc
os.environ["PYTHONIOENCODING"] = "utf-8"

from pathlib import Path
from collections import Counter
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import resnet50
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import umap
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from skimage import io as skio

DEVICE = "cpu"
BATCH_SIZE = 8
MAX_PER_CLASS = 80  # smaller subset for faster UMAP

KNOWN_CLASSES = ["Bacterial_Blight", "Brown_Spot", "Leaf_Blast", "Neck_Blast", "Tungro", "Healthy"]
COLORS = ['#E74C3C','#F39C12','#27AE60','#2980B9','#8E44AD','#1ABC9C']

CHECKPOINT_DIR = Path(r"D:\水稻数据集\文章\experiment\output\cnn_checkpoints")
OUTPUT_DIR = Path(r"D:\水稻数据集\文章\experiment\figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PRIMARY_TEST = Path(r"D:\水稻数据集\图片\validation_organized\test")
KAGGLE_DIR = Path(r"D:\水稻数据集\图片\03_Kaggle_extra\rice leafs\test")

IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
TR = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

# Kaggle-extra class name mapping
KAGGLE_STANDARD = {
    "brown spot": "Brown_Spot", "bacterial leaf blight": "Bacterial_Blight",
    "leaf blast": "Leaf_Blast", "neck blast": "Neck_Blast",
    "healthy": "Healthy", "tungro": "Tungro",
    # unknown classes (near-distance):
    "leaf scald": "UNK_Leaf_Scald", "narrow brown spot": "UNK_Narrow_Brown",
    "rice hispa": "UNK_Rice_Hispa", "sheath blight": "UNK_Sheath_Blight",
}

def p(msg):
    print(msg, flush=True)


def load_images(root_dir, max_per_class=MAX_PER_CLASS):
    """Load image paths with class labels. Returns [(path, std_label), ...]."""
    samples = []
    cnt = Counter()
    for subdir in sorted(root_dir.iterdir()):
        if not subdir.is_dir():
            continue
        cls_name = subdir.name.lower().strip()
        std_name = KAGGLE_STANDARD.get(cls_name, cls_name)
        for img_path in list(subdir.glob("*.[jJ][pP]*[gG]")) + list(subdir.glob("*.[pP][nN][gG]")):
            if cnt[std_name] >= max_per_class:
                break
            samples.append((str(img_path), std_name))
            cnt[std_name] += 1
    p(f"  Loaded {len(samples)} images in {len(cnt)} classes: {dict(cnt)}")
    return samples


class SafeDS(Dataset):
    """Dataset with error handling for corrupted images."""
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            img = Image.open(path).convert("RGB")
            return self.transform(img), label, path
        except Exception:
            return torch.zeros(3, 224, 224), label, path  # fallback


def extract_cnn_features(model, ds):
    ld = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    feats, labels = [], []
    with torch.no_grad():
        for x, lbs, _ in ld:
            x = x.to(DEVICE)
            feat = model.conv1(x); feat = model.bn1(feat); feat = model.relu(feat)
            feat = model.maxpool(feat)
            feat = model.layer1(feat); feat = model.layer2(feat)
            feat = model.layer3(feat); feat = model.layer4(feat)
            feat = model.avgpool(feat).squeeze(-1).squeeze(-1)
            feats.append(feat.cpu().numpy())
            labels.extend(lbs)
    return np.concatenate(feats), labels


# ═══════════════════════════ 1. CNN CROSS-DATASET ═══════════════════════════
p("=== 1. CNN Cross-Dataset UMAP ===")

ckpt = torch.load(CHECKPOINT_DIR / "cnn_Bacterial_Blight_seed42.pth", map_location=DEVICE)
model = resnet50(weights=None)
model.fc = nn.Linear(2048, 5)
model.load_state_dict(ckpt['model'])
model = model.to(DEVICE)
model.eval()

# Primary
primary_samples = load_images(PRIMARY_TEST, max_per_class=MAX_PER_CLASS)
primary_ds = SafeDS(primary_samples, TR)
feats_p, labels_p = extract_cnn_features(model, primary_ds)
p(f"  Primary features: {feats_p.shape}")

# Kaggle-extra (known 6 classes only for cross-dataset)
kaggle_known_names = {"Brown_Spot", "Bacterial_Blight", "Leaf_Blast", "Neck_Blast", "Healthy", "Tungro"}
kaggle_samples = [(p, l) for p, l in load_images(KAGGLE_DIR, max_per_class=MAX_PER_CLASS)
                  if l in kaggle_known_names]
kaggle_ds = SafeDS(kaggle_samples, TR)
feats_k, labels_k = extract_cnn_features(model, kaggle_ds)
p(f"  Kaggle-extra features: {feats_k.shape}")

del model; gc.collect()

# Combine & UMAP
n_p, n_k = feats_p.shape[0], feats_k.shape[0]
combined = np.concatenate([feats_p, feats_k])
sources = np.array(["Primary"] * n_p + ["Kaggle-extra"] * n_k)
p(f"  Combined: {n_p} + {n_k} = {combined.shape[0]} samples, running UMAP...")

reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1, verbose=False)
emb = reducer.fit_transform(combined)

# Plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

for label, color, marker, alpha in [("Primary", "#2196F3", 'o', 0.5), ("Kaggle-extra", "#FF5722", 's', 0.7)]:
    mask = sources == label
    ax1.scatter(emb[mask, 0], emb[mask, 1], c=color, marker=marker, s=10, alpha=alpha, label=label, edgecolors='none')
ax1.set_title("Feature Distribution by Dataset Source", fontsize=11, fontweight='bold')
ax1.legend(fontsize=10, markerscale=2); ax1.set_xticks([]); ax1.set_yticks([])

for i, cls in enumerate(KNOWN_CLASSES):
    mask_p = np.array([l == cls for l in labels_p])
    if mask_p.sum() > 0:
        ax2.scatter(emb[:n_p][mask_p, 0], emb[:n_p][mask_p, 1], c=COLORS[i], s=8, alpha=0.6, label=cls.replace('_', ' '))
ax2.scatter(emb[n_p:, 0], emb[n_p:, 1], c='#333333', marker='x', s=25, alpha=0.8, label='Kaggle-extra')
ax2.set_title("Class Structure + Kaggle-extra Distribution Shift", fontsize=11, fontweight='bold')
ax2.legend(fontsize=7, ncol=2, markerscale=2); ax2.set_xticks([]); ax2.set_yticks([])

fig.suptitle("CNN (ResNet-50) Feature Space: Cross-Dataset Distribution Shift", fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
fig.savefig(OUTPUT_DIR / "fig_umap_cross_dataset.png", dpi=300, bbox_inches='tight', facecolor='white')
fig.savefig(OUTPUT_DIR / "fig_umap_cross_dataset.pdf", dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
p("  [OK] fig_umap_cross_dataset.png")

# ═══════════════════════════ 2. SVM COLOR ABLATION ═══════════════════════════
p("\n=== 2. SVM Colour Ablation UMAP ===")

def extract_rgb(img_path):
    try:
        img = skio.imread(img_path)
        if img.ndim == 2: img = np.stack([img]*3, axis=-1)
        img = img[:,:,:3]
        gray = (0.299*img[:,:,0] + 0.587*img[:,:,1] + 0.114*img[:,:,2]).astype(np.uint8)
        color = np.concatenate([np.histogram(img[:,:,c], bins=16, range=(0,256))[0].astype(np.float32)/img.shape[0]/img.shape[1] for c in range(3)])
        glcm = graycomatrix(gray, [1], [0, np.pi/2], 256, symmetric=True, normed=True)
        glcm_f = np.concatenate([graycoprops(glcm, p).flatten() for p in ['contrast','dissimilarity','homogeneity','energy','correlation']])
        lbp = local_binary_pattern(gray, 8, 1, 'uniform')
        lbp_f = np.histogram(lbp, 10, (0,10))[0].astype(np.float32)/lbp.size
        h, w = gray.shape
        cells = [gray[:h//2,:w//2], gray[:h//2,w//2:], gray[h//2:,:w//2], gray[h//2:,w//2:]]
        sp_f = np.concatenate([[c.mean()/255, c.std()/255] for c in cells])
        return np.concatenate([color, glcm_f, lbp_f, sp_f]).astype(np.float32)
    except:
        return np.zeros(86, dtype=np.float32)

def extract_grayonly(img_path):
    try:
        img = skio.imread(img_path)
        if img.ndim == 2: gray = img
        else: gray = (0.299*img[:,:,0] + 0.587*img[:,:,1] + 0.114*img[:,:,2]).astype(np.uint8)
        glcm = graycomatrix(gray, [1], [0, np.pi/2], 256, symmetric=True, normed=True)
        glcm_f = np.concatenate([graycoprops(glcm, p).flatten() for p in ['contrast','dissimilarity','homogeneity','energy','correlation']])
        lbp = local_binary_pattern(gray, 8, 1, 'uniform')
        lbp_f = np.histogram(lbp, 10, (0,10))[0].astype(np.float32)/lbp.size
        h, w = gray.shape
        cells = [gray[:h//2,:w//2], gray[:h//2,w//2:], gray[h//2:,:w//2], gray[h//2:,w//2:]]
        sp_f = np.concatenate([[c.mean()/255, c.std()/255] for c in cells])
        return np.concatenate([glcm_f, lbp_f, sp_f]).astype(np.float32)
    except:
        return np.zeros(38, dtype=np.float32)

svm_samples = load_images(PRIMARY_TEST, max_per_class=50)
svm_rgb, svm_gray, svm_labels = [], [], []
p(f"  Extracting SVM features for {len(svm_samples)} images...")
for path, label in svm_samples:
    svm_rgb.append(extract_rgb(path))
    svm_gray.append(extract_grayonly(path))
    svm_labels.append(label)
svm_rgb = np.array(svm_rgb); svm_gray = np.array(svm_gray)
p(f"  RGB: {svm_rgb.shape}, Gray: {svm_gray.shape}")

p("  UMAP fitting...")
emb_rgb = reducer.fit_transform(svm_rgb)
emb_gray = reducer.fit_transform(svm_gray)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
unique = sorted(set(svm_labels))
for i, cls in enumerate(unique):
    mask = np.array([l == cls for l in svm_labels])
    ax1.scatter(emb_rgb[mask,0], emb_rgb[mask,1], c=COLORS[i], s=15, alpha=0.7, edgecolors='none')
    ax2.scatter(emb_gray[mask,0], emb_gray[mask,1], c=COLORS[i], s=15, alpha=0.7, edgecolors='none')
ax1.set_title("SVM RGB (86-dim, 56% colour)", fontsize=11, fontweight='bold')
ax2.set_title("SVM Grayscale (38-dim, texture only)", fontsize=11, fontweight='bold')
for ax in [ax1, ax2]: ax.set_xticks([]); ax.set_yticks([])
fig.legend([c.replace('_',' ') for c in unique], loc='lower center', ncol=6, fontsize=8, markerscale=2)
fig.suptitle("SVM Feature Space: Colour Confounding Visualised", fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout(rect=[0, 0.08, 1, 0.95])
fig.savefig(OUTPUT_DIR / "fig_umap_svm_color.png", dpi=300, bbox_inches='tight', facecolor='white')
fig.savefig(OUTPUT_DIR / "fig_umap_svm_color.pdf", dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
p("  [OK] fig_umap_svm_color.png")

p("\n=== ALL DONE ===")
