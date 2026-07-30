# -*- coding: utf-8 -*-
"""P2: UMAP feature space visualization for all 4 methods."""
import sys, os, json, gc
os.environ["PYTHONIOENCODING"] = "utf-8"

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import resnet50
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import umap
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from skimage.color import rgb2gray
from skimage import io as skio

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 8

KNOWN_CLASSES = ["Bacterial_Blight", "Brown_Spot", "Leaf_Blast", "Neck_Blast", "Tungro", "Healthy"]
CLASS_LABELS = ["Bact.Blight", "Brown Spot", "Leaf Blast", "Neck Blast", "Tungro", "Healthy", "UNKNOWN"]
CLASS_COLORS = ['#E74C3C','#F39C12','#27AE60','#2980B9','#8E44AD','#1ABC9C','#000000']

VALIDATION_DIR = Path(r"D:\水稻数据集\图片\validation_organized")
CHECKPOINT_DIR = Path(r"D:\水稻数据集\文章\experiment\output\cnn_checkpoints")
OUTPUT_DIR = Path(r"D:\水稻数据集\文章\experiment\output")
UMAP_DIR = Path(r"D:\水稻数据集\文章\experiment\figures")
UMAP_DIR.mkdir(parents=True, exist_ok=True)

IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
TRANSFORM = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

def p(msg):
    print(msg, flush=True)

p(f"Device: {DEVICE}")

class TestDS(Dataset):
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

ALL_CLASSES = KNOWN_CLASSES  # all 6
ds = TestDS(VALIDATION_DIR, "test", ALL_CLASSES, TRANSFORM)
# Subsample: max 100 per class for UMAP speed
from collections import defaultdict
cls_samples = defaultdict(list)
for i in range(len(ds)):
    _, label, cls_name, path = ds[i]
    if len(cls_samples[label]) < 100:
        cls_samples[label].append(i)
indices = sorted(sum(cls_samples.values(), []))
p(f"Test samples for UMAP: {len(indices)} ({len(ds)} total)")


# ═══════════════════════════ 1. CNN Features ═══════════════════════════
p("\n=== CNN Feature Extraction ===")
UNK_CLS = "Bacterial_Blight"  # use as unknown class for demo
known_idx = [i for i, c in enumerate(KNOWN_CLASSES) if c != UNK_CLS]
unk_idx = KNOWN_CLASSES.index(UNK_CLS)
n_known = len(known_idx)

ckpt = torch.load(CHECKPOINT_DIR / f"cnn_{UNK_CLS}_seed42.pth", map_location=DEVICE)
model = resnet50(weights=None)
model.fc = nn.Linear(2048, n_known)
model.load_state_dict(ckpt['model'])
model = model.to(DEVICE)
model.eval()

cnn_feats, cnn_labels = [], []
subset_ld = DataLoader(torch.utils.data.Subset(ds, indices), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
with torch.no_grad():
    for x, y, cls_name, _ in subset_ld:
        x = x.to(DEVICE)
        feat = model.conv1(x); feat = model.bn1(feat); feat = model.relu(feat)
        feat = model.maxpool(feat)
        feat = model.layer1(feat); feat = model.layer2(feat)
        feat = model.layer3(feat); feat = model.layer4(feat)
        feat = model.avgpool(feat).squeeze(-1).squeeze(-1)
        cnn_feats.append(feat.cpu().numpy())
        # Mark unknown class
        for yi, ci in zip(y, cls_name):
            cnn_labels.append(KNOWN_CLASSES.index(ci) if ci != UNK_CLS else 6)  # 6 = unknown
cnn_feats = np.concatenate(cnn_feats)
cnn_labels = np.array(cnn_labels)
p(f"CNN features: {cnn_feats.shape}, classes: {len(np.unique(cnn_labels))}")
del model; gc.collect(); torch.cuda.empty_cache()


# ═══════════════════════════ 2. CLIP Features ═══════════════════════════
p("\n=== CLIP Feature Extraction ===")
sys.path.insert(0, str(Path(r"D:\水稻数据集\文章\experiment")))
from clip_adapter import load as clip_load
clip_model, _ = clip_load("ViT-B/32", DEVICE)
clip_model.eval()

# Get text features for G2 prompts (same as original experiment)
PROMPTS_G2 = {
    "Brown_Spot": "Brown Spot, a common fungal rice leaf disease",
    "Leaf_Blast": "Leaf Blast, a common fungal rice leaf disease",
    "Neck_Blast": "Neck Blast, a fungal rice disease affecting the panicle",
    "Bacterial_Blight": "Bacterial Blight, a common bacterial rice leaf disease",
    "Tungro": "Tungro, a common viral rice disease",
    "Healthy": "Healthy rice leaf, normal green leaf without disease",
}
import open_clip
tokenizer = open_clip.get_tokenizer("ViT-B-32")
text_tokens = {}
for cls_name in KNOWN_CLASSES:
    if cls_name != UNK_CLS:
        tokens = tokenizer([PROMPTS_G2[cls_name]]).to(DEVICE)
        with torch.no_grad():
            text_tokens[cls_name] = clip_model.encode_text(tokens)
            text_tokens[cls_name] = text_tokens[cls_name] / text_tokens[cls_name].norm(dim=-1, keepdim=True)

clip_feats, clip_labels = [], []
with torch.no_grad():
    for x, y, cls_name, _ in subset_ld:
        img_feat = clip_model.encode_image(x.to(DEVICE))
        img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
        clip_feats.append(img_feat.cpu().numpy())
        for ci in cls_name:
            clip_labels.append(KNOWN_CLASSES.index(ci) if ci != UNK_CLS else 6)
clip_feats = np.concatenate(clip_feats)
clip_labels = np.array(clip_labels)
p(f"CLIP features: {clip_feats.shape}")
del clip_model; gc.collect(); torch.cuda.empty_cache()


# ═══════════════════════════ 3. SVM Handcrafted Features ═══════════════════════════
p("\n=== SVM Handcrafted Feature Extraction ===")

def extract_handcrafted(img_path):
    """Extract color + GLCM + LBP + spatial features."""
    try:
        img = skio.imread(img_path)
        if img.ndim == 2:
            img = np.stack([img]*3, axis=-1)
        img = img[:,:,:3]
        gray = (0.299*img[:,:,0] + 0.587*img[:,:,1] + 0.114*img[:,:,2]).astype(np.uint8)

        # Color histograms (RGB, 16 bins per channel)
        color_feat = [np.histogram(img[:,:,c], bins=16, range=(0,256))[0].astype(np.float32)/img.shape[0]/img.shape[1]
                      for c in range(3)]
        color_feat = np.concatenate(color_feat)  # 48

        # GLCM texture (4 directions, averaged)
        glcm = graycomatrix(gray, distances=[1], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
                           levels=256, symmetric=True, normed=True)
        glcm_feat = np.concatenate([
            graycoprops(glcm, 'contrast').flatten(),
            graycoprops(glcm, 'dissimilarity').flatten(),
            graycoprops(glcm, 'homogeneity').flatten(),
            graycoprops(glcm, 'energy').flatten(),
            graycoprops(glcm, 'correlation').flatten(),
        ])  # 20

        # LBP
        lbp = local_binary_pattern(gray, P=8, R=1, method='uniform')
        lbp_feat = np.histogram(lbp, bins=10, range=(0,10))[0].astype(np.float32)/lbp.size  # 10

        # Spatial pyramid (2x2 grid mean/std)
        h, w = gray.shape
        cells = [gray[:h//2,:w//2], gray[:h//2,w//2:], gray[h//2:,:w//2], gray[h//2:,w//2:]]
        spatial_feat = np.concatenate([[c.mean()/255, c.std()/255] for c in cells])  # 8

        return np.concatenate([color_feat, glcm_feat, lbp_feat, spatial_feat])  # 86 dims
    except Exception as e:
        return np.zeros(86, dtype=np.float32)

svm_feats, svm_labels = [], []
for idx in indices[:200]:  # subset for speed
    _, label, cls_name, path = ds[idx]
    feat = extract_handcrafted(path)
    svm_feats.append(feat)
    svm_labels.append(KNOWN_CLASSES.index(cls_name) if cls_name != UNK_CLS else 6)
svm_feats = np.array(svm_feats)
svm_labels = np.array(svm_labels)
p(f"SVM features: {svm_feats.shape}")


# ═══════════════════════════ 4. DINOv2 Features ═══════════════════════════
p("\n=== DINOv2 Feature Extraction ===")
dinov2 = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')
dinov2 = dinov2.to(DEVICE)
dinov2.eval()

dino_feats, dino_labels = [], []
dino_transform = transforms.Compose([
    transforms.Resize(224), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

class DinoDS(Dataset):
    def __init__(self, ds, indices):
        self.samples = [(ds[i][3], ds[i][1], ds[i][2]) for i in indices]  # (path, label, cls_name)
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        path, label, cls_name = self.samples[idx]
        return dino_transform(Image.open(path).convert("RGB")), label, cls_name

dino_ds = DinoDS(ds, indices[:200])
dino_ld = DataLoader(dino_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
with torch.no_grad():
    for x, y, cls_name in dino_ld:
        feat = dinov2(x.to(DEVICE))
        dino_feats.append(feat.cpu().numpy())
        for ci in cls_name:
            dino_labels.append(KNOWN_CLASSES.index(ci) if ci != UNK_CLS else 6)
dino_feats = np.concatenate(dino_feats)
dino_labels = np.array(dino_labels)
p(f"DINOv2 features: {dino_feats.shape}")
del dinov2; gc.collect(); torch.cuda.empty_cache()


# ═══════════════════════════ UMAP + Plot ═══════════════════════════
p("\n=== Running UMAP ===")
reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1, verbose=False)

datasets = [
    ("CNN (ResNet-50 + Proto)", cnn_feats, cnn_labels),
    ("CLIP (ViT-B/32 G2)", clip_feats, clip_labels),
    ("SVM (Handcrafted 86D)", svm_feats, svm_labels),
    ("DINOv2 (ViT-B/14)", dino_feats, dino_labels),
]

fig, axes = plt.subplots(2, 2, figsize=(14, 12))
axes = axes.flatten()

for ax, (name, feats, labels) in zip(axes, datasets):
    p(f"  UMAP: {name} ({feats.shape[0]} samples, {feats.shape[1]} dims)")
    emb = reducer.fit_transform(feats)

    for lbl in range(7):  # 6 known + 1 unknown
        mask = labels == lbl
        if mask.sum() == 0:
            continue
        marker = 'o' if lbl < 6 else 'X'
        size = 8 if lbl < 6 else 35
        alpha = 0.6 if lbl < 6 else 1.0
        zorder = 2 if lbl < 6 else 10
        edgecolor = 'black' if lbl == 6 else 'none'
        linewidth = 0.8 if lbl == 6 else 0
        label = CLASS_LABELS[lbl] if lbl == 6 or mask.sum() > 5 else None
        ax.scatter(emb[mask, 0], emb[mask, 1], c=CLASS_COLORS[lbl], marker=marker,
                  s=size, alpha=alpha, zorder=zorder, edgecolor=edgecolor,
                  linewidths=linewidth, label=label)

    ax.set_title(name, fontsize=12, fontweight='bold')
    ax.set_xticks([]); ax.set_yticks([])

# Shared legend at bottom
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncol=7, fontsize=8, markerscale=1.5)
fig.suptitle(f"UMAP Feature Space Visualization — Unknown Class: {UNK_CLS}",
             fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout(rect=[0, 0.05, 1, 0.97])
out_path = UMAP_DIR / "fig_umap_comparison.png"
fig.savefig(out_path, dpi=200, bbox_inches='tight')
plt.close()
p(f"[OK] {out_path}")

p("\n=== P2 DONE ===")
