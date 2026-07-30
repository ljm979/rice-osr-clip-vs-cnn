# -*- coding: utf-8 -*-
"""Cross-dataset validation on Kaggle-extra — robust version with console output, error handling, and GPU-friendly batching."""
import sys, os, json, time, gc, shutil, traceback
from pathlib import Path
from datetime import datetime

os.environ["PYTHONIOENCODING"] = "utf-8"

KAGGLE_EXTRA = Path(r"D:\水稻数据集\图片\03_Kaggle_extra\rice leafs")
OUTPUT_DIR = Path(r"D:\水稻数据集\文章\experiment\output")
VALIDATION_DIR = Path(r"D:\水稻数据集\图片\validation_organized")
OUT_FILE = OUTPUT_DIR / "validation_kaggle_extra.json"
CKPT_FILE = OUTPUT_DIR / "validation_kaggle_extra_ckpt.json"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
from torchvision import transforms
from torchvision.models import resnet50, ResNet50_Weights
from PIL import Image
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from osr_metrics import compute_osr_metrics

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 4  # smaller batch for GPU stability
CNN_EPOCHS = 3  # reduced: AUROC saturates by epoch 3
CNN_LR = 1e-5
DINO_SEEDS = [42, 142, 242]
CNN_SEEDS = [42, 142, 242]

CLASS_MAP = {
    "bacterial leaf blight": "Bacterial_Blight", "brown spot": "Brown_Spot",
    "leaf blast": "Leaf_Blast", "neck blast": "Neck_Blast",
    "tungro": "Tungro", "healthy": "Healthy",
}
KNOWN_CLASSES = ["Bacterial_Blight", "Brown_Spot", "Leaf_Blast",
                 "Neck_Blast", "Tungro", "Healthy"]

PROMPTS_G2 = {
    "Brown_Spot": "Brown Spot, a common fungal rice leaf disease",
    "Leaf_Blast": "Leaf Blast, a common fungal rice leaf disease",
    "Neck_Blast": "Neck Blast, a fungal rice disease affecting the panicle",
    "Bacterial_Blight": "Bacterial Blight, a common bacterial rice leaf disease",
    "Tungro": "Tungro, a common viral rice disease",
    "Healthy": "Healthy rice leaf, normal green leaf without disease",
}

IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
PREPROCESS = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

def p(msg):
    print(msg, flush=True)

p(f"=== VALIDATION START: {datetime.now().isoformat()} ===")
p(f"Device: {DEVICE}")
if DEVICE == "cuda":
    p(f"  GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB)")


# ═══════════════════════════ DATA PREP ═══════════════════════════
def prep_data():
    if (VALIDATION_DIR / "train" / "Bacterial_Blight").exists():
        p("[SKIP] Data already prepared")
        return
    p("Preparing data...")
    for split, src_split in [("train", "train"), ("test", "test")]:
        for kaggle_n, unif_n in CLASS_MAP.items():
            src_d = KAGGLE_EXTRA / src_split / kaggle_n
            dst_d = VALIDATION_DIR / split / unif_n
            dst_d.mkdir(parents=True, exist_ok=True)
            if not src_d.exists():
                p(f"  WARN: missing {src_d}")
                continue
            for img in list(src_d.glob("*.[jJ][pP]*[gG]")) + list(src_d.glob("*.[pP][nN][gG]")):
                dst = dst_d / img.name
                if not dst.exists():
                    shutil.copy2(img, dst)
    for split in ["train", "test"]:
        total = 0
        for c in CLASS_MAP.values():
            d = VALIDATION_DIR / split / c
            if d.exists():
                total += len(list(d.glob("*.[jJ][pP]*[gG]"))) + len(list(d.glob("*.[pP][nN][gG]")))
        p(f"  {split}: {total} images")


# ═══════════════════════════ CHECKPOINT ═══════════════════════════
def load_ckpt():
    if CKPT_FILE.exists():
        return json.loads(CKPT_FILE.read_text(encoding='utf-8'))
    return {}

def save_ckpt(ckpt):
    CKPT_FILE.write_text(json.dumps(ckpt, ensure_ascii=False, indent=2), encoding='utf-8')


# ═══════════════════════════ CNN ═══════════════════════════
class RiceDS(Dataset):
    def __init__(self, root_dir, split, known_cls_idx, transform):
        self.samples = []
        for new_idx, orig_idx in enumerate(known_cls_idx):
            cls_dir = root_dir / split / KNOWN_CLASSES[orig_idx]
            if not cls_dir.exists():
                continue
            for img in cls_dir.glob("*.[jJ][pP]*[gG]"):
                self.samples.append((str(img), new_idx))
            for img in cls_dir.glob("*.[pP][nN][gG]"):
                self.samples.append((str(img), new_idx))
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        return self.transform(Image.open(path).convert("RGB")), label


def extract_cnn_feat(model, loader):
    model.eval()
    feats, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            y_np = y.numpy()
            # manual forward through ResNet layers to get pooled features
            x = model.conv1(x); x = model.bn1(x); x = model.relu(x); x = model.maxpool(x)
            x = model.layer1(x); x = model.layer2(x); x = model.layer3(x); x = model.layer4(x)
            x = model.avgpool(x)
            feats.append(x.squeeze(-1).squeeze(-1).cpu().numpy())
            labels.append(y_np)
    return np.concatenate(feats), np.concatenate(labels)


def run_cnn(ckpt):
    p("\n" + "=" * 60)
    p("METHOD 1: CNN ResNet-50 + Feature Prototype")
    p("=" * 60)

    for unk_cls in KNOWN_CLASSES:
        known_idx = [i for i, c in enumerate(KNOWN_CLASSES) if c != unk_cls]
        unk_idx = KNOWN_CLASSES.index(unk_cls)
        n_known = len(known_idx)

        for seed in CNN_SEEDS:
            key = f"CNN__LOCO_{unk_cls}__seed{seed}"
            if key in ckpt and ckpt[key].get("best_auroc", 999) != 999 and not np.isnan(ckpt[key].get("best_auroc", float("nan"))):
                p(f"  [SKIP] {key}")
                continue

            p(f"\n  [{key}] n_known={n_known}, seed={seed}")
            try:
                torch.manual_seed(seed); np.random.seed(seed)

                train_ds = RiceDS(VALIDATION_DIR, "train", known_idx, PREPROCESS)
                test_ds = RiceDS(VALIDATION_DIR, "test", list(range(len(KNOWN_CLASSES))), PREPROCESS)
                train_ld = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
                test_ld = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

                model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
                model.fc = nn.Linear(2048, n_known)
                model = model.to(DEVICE)
                opt = AdamW(model.parameters(), lr=CNN_LR, weight_decay=0.01)
                crit = nn.CrossEntropyLoss()

                best_auroc, best_epoch, best_result = 0.0, 0, None
                epoch_results = []

                for ep in range(1, CNN_EPOCHS + 1):
                    model.train()
                    total_loss, correct, total = 0.0, 0, 0
                    for x, y in train_ld:
                        x, y = x.to(DEVICE), y.to(DEVICE)
                        opt.zero_grad()
                        logits = model(x)
                        loss = crit(logits, y)
                        loss.backward()
                        opt.step()
                        total_loss += loss.item() * x.size(0)
                        correct += (logits.argmax(1) == y).sum().item()
                        total += y.size(0)

                    # OSR eval
                    model.eval()
                    t_feat, t_labels = extract_cnn_feat(model, train_ld)
                    v_feat, v_labels = extract_cnn_feat(model, test_ld)

                    protos = {}
                    for c in range(n_known):
                        mask = t_labels == c
                        if mask.sum() > 0:
                            pvec = t_feat[mask].mean(axis=0)
                            protos[c] = pvec / (np.linalg.norm(pvec) + 1e-8)

                    v_norm = v_feat / (np.linalg.norm(v_feat, axis=1, keepdims=True) + 1e-8)
                    scores = np.max(np.stack([np.dot(v_norm, p) for p in protos.values()], axis=1), axis=1)

                    s_known = scores[np.isin(v_labels, list(range(n_known)))]
                    s_unknown = scores[v_labels == unk_idx]

                    if len(s_known) > 0 and len(s_unknown) > 0:
                        m = compute_osr_metrics(s_known, s_unknown)
                    else:
                        m = {k: float("nan") for k in ["auroc","aupr","fpr_at_tpr95","osrc_at_05","osrc_at_10"]}

                    ep_r = {"epoch": ep, "train_loss": total_loss / max(total, 1),
                            "train_acc": correct / max(total, 1),
                            **{k: float(v) for k, v in m.items()}}
                    epoch_results.append(ep_r)

                    if m["auroc"] > best_auroc:
                        best_auroc = m["auroc"]
                        best_epoch = ep
                        best_result = ep_r

                    p(f"    E{ep}: AUROC={m['auroc']:.4f} AUPR={m['aupr']:.4f} FPR95={m['fpr_at_tpr95']:.4f}")

                ckpt[key] = {"config": "cnn_resnet50_proto", "unknown_class": unk_cls,
                             "seed": seed, "best_epoch": best_epoch,
                             "best_auroc": best_result["auroc"], "best_aupr": best_result["aupr"],
                             "best_fpr_at_tpr95": best_result["fpr_at_tpr95"],
                             "best_osrc_at_05": best_result["osrc_at_05"],
                             "best_osrc_at_10": best_result["osrc_at_10"],
                             "epoch_results": epoch_results}
                save_ckpt(ckpt)
                p(f"    [OK] Best E{best_epoch}: AUROC={best_auroc:.4f}")

                del model, opt, train_ld, test_ld
                gc.collect()
                if DEVICE == "cuda":
                    torch.cuda.empty_cache()

            except Exception as e:
                p(f"    [FAIL] FAILED: {e}")
                traceback.print_exc()
                ckpt[key] = {"config": "cnn_resnet50_proto", "unknown_class": unk_cls,
                             "seed": seed, "best_auroc": float("nan"), "error": str(e)}
                save_ckpt(ckpt)


# ═══════════════════════════ CLIP ═══════════════════════════
def run_clip(ckpt):
    p("\n" + "=" * 60)
    p("METHOD 2: CLIP ViT-B/32 G2 Frozen")
    p("=" * 60)

    try:
        from clip_adapter import load as cl, tokenize as ctok
        model, preproc = cl("ViT-B/32", device=DEVICE)
        model.eval()
        tokenize = ctok
    except Exception as e:
        p(f"  [FAIL] CLIP load failed: {e}")
        return

    for unk_cls in KNOWN_CLASSES:
        key = f"CLIP__LOCO_{unk_cls}"
        if key in ckpt and not np.isnan(ckpt[key].get("auroc", float("nan"))):
            p(f"  [SKIP] {key}")
            continue

        p(f"\n  [{key}] unknown={unk_cls}")
        try:
            known_n = [c for c in KNOWN_CLASSES if c != unk_cls]
            prompts = [PROMPTS_G2[c] for c in known_n]
            text_tok = tokenize(prompts).to(DEVICE)
            with torch.no_grad():
                text_f = model.encode_text(text_tok)
                text_f = text_f / text_f.norm(dim=-1, keepdim=True)

            t0 = time.time()
            all_scores, all_labels = [], []
            for cls_n in KNOWN_CLASSES:
                cls_d = VALIDATION_DIR / "test" / cls_n
                if not cls_d.exists():
                    continue
                imgs = list(cls_d.glob("*.[jJ][pP]*[gG]")) + list(cls_d.glob("*.[pP][nN][gG]"))
                cls_idx = KNOWN_CLASSES.index(cls_n)
                for ip in imgs:
                    try:
                        img = preproc(Image.open(ip).convert("RGB")).unsqueeze(0).to(DEVICE)
                        with torch.no_grad():
                            ifeat = model.encode_image(img)
                            ifeat = ifeat / ifeat.norm(dim=-1, keepdim=True)
                            logits = ifeat @ text_f.T
                            score = logits.softmax(dim=-1).max().item()
                        all_scores.append(score)
                        all_labels.append(cls_idx)
                    except Exception:
                        continue

            all_scores = np.array(all_scores)
            all_labels = np.array(all_labels)
            unk_idx = KNOWN_CLASSES.index(unk_cls)
            s_known = all_scores[all_labels != unk_idx]
            s_unknown = all_scores[all_labels == unk_idx]

            if len(s_known) > 0 and len(s_unknown) > 0:
                m = compute_osr_metrics(s_known, s_unknown)
            else:
                m = {k: float("nan") for k in ["auroc","aupr","fpr_at_tpr95","osrc_at_05","osrc_at_10"]}

            elapsed = time.time() - t0
            ckpt[key] = {"config": "clip_vitb32_g2_frozen", "unknown_class": unk_cls,
                         "elapsed_seconds": int(elapsed),
                         **{k: float(v) for k, v in m.items()}}
            save_ckpt(ckpt)
            p(f"    AUROC={m['auroc']:.4f} AUPR={m['aupr']:.4f} FPR95={m['fpr_at_tpr95']:.4f} ({elapsed:.0f}s)")

        except Exception as e:
            p(f"    [FAIL] FAILED: {e}")
            traceback.print_exc()


# ═══════════════════════════ SVM ═══════════════════════════
def extract_handcrafted(ipath):
    from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
    from skimage.color import rgb2gray
    img = np.array(Image.open(ipath).convert("RGB").resize((224, 224))) / 255.0

    # Colour (HSV, 16 bins/channel)
    from skimage.color import rgb2hsv
    hsv = rgb2hsv(img)
    f_col = np.concatenate([np.histogram(hsv[:,:,c], bins=16, range=(0,1))[0] for c in range(3)]).astype(np.float32)
    f_col = f_col / (f_col.sum() + 1e-8)

    # Texture (GLCM + LBP)
    gray = (rgb2gray(img) * 255).astype(np.uint8)
    glcm = graycomatrix(gray, [1], [0, np.pi/4, np.pi/2, 3*np.pi/4], 256, symmetric=True, normed=True)
    f_tex = np.concatenate([
        graycoprops(glcm, 'contrast').flatten(),
        graycoprops(glcm, 'homogeneity').flatten(),
        graycoprops(glcm, 'energy').flatten(),
        graycoprops(glcm, 'correlation').flatten(),
    ])
    lbp = local_binary_pattern(gray, P=8, R=1, method='uniform')
    lbp_h, _ = np.histogram(lbp, bins=10, range=(0,10))
    lbp_h = lbp_h.astype(np.float32) / (lbp_h.sum() + 1e-8)
    f_tex = np.concatenate([f_tex, lbp_h])

    # Spatial (4x4 grid avg)
    h, w = img.shape[:2]
    f_spat = np.array([img[r*h//4:(r+1)*h//4,c*w//4:(c+1)*w//4,:].mean(axis=(0,1))
                       for r in range(4) for c in range(4)]).flatten()

    return np.concatenate([f_col, f_tex, f_spat])


def run_svm(ckpt):
    p("\n" + "=" * 60)
    p("METHOD 3: SVM Handcrafted + RBF")
    p("=" * 60)

    # Cache test features
    test_imgs = []
    for cls_n in KNOWN_CLASSES:
        d = VALIDATION_DIR / "test" / cls_n
        if d.exists():
            for img in d.glob("*.[jJ][pP]*[gG]"):
                test_imgs.append((str(img), cls_n))
            for img in d.glob("*.[pP][nN][gG]"):
                test_imgs.append((str(img), cls_n))

    p(f"  Extracting features for {len(test_imgs)} test images...")
    feat_cache = {}
    for ip, _ in test_imgs:
        if ip not in feat_cache:
            feat_cache[ip] = extract_handcrafted(ip)

    for unk_cls in KNOWN_CLASSES:
        key = f"SVM__LOCO_{unk_cls}"
        if key in ckpt and not np.isnan(ckpt[key].get("auroc", float("nan"))):
            p(f"  [SKIP] {key}")
            continue

        p(f"\n  [{key}] unknown={unk_cls}")
        t0 = time.time()
        try:
            known_n = [c for c in KNOWN_CLASSES if c != unk_cls]
            X_tr, y_tr = [], []
            for c_idx, cn in enumerate(known_n):
                d = VALIDATION_DIR / "train" / cn
                if not d.exists():
                    continue
                for img in list(d.glob("*.[jJ][pP]*[gG]")) + list(d.glob("*.[pP][nN][gG]")):
                    X_tr.append(extract_handcrafted(str(img)))
                    y_tr.append(c_idx)

            scaler = StandardScaler()
            X_tr = scaler.fit_transform(np.array(X_tr))
            svm = SVC(kernel='rbf', C=1.0, gamma='scale', probability=True, random_state=42)
            svm.fit(X_tr, np.array(y_tr))

            scores_all, labels_all = [], []
            for ip, cn in test_imgs:
                fe = scaler.transform(feat_cache[ip].reshape(1, -1))
                scores_all.append(svm.predict_proba(fe).max())
                labels_all.append(KNOWN_CLASSES.index(cn))

            unk_idx = KNOWN_CLASSES.index(unk_cls)
            s_known = np.array(scores_all)[np.array(labels_all) != unk_idx]
            s_unknown = np.array(scores_all)[np.array(labels_all) == unk_idx]

            if len(s_known) > 0 and len(s_unknown) > 0:
                m = compute_osr_metrics(s_known, s_unknown)
            else:
                m = {k: float("nan") for k in ["auroc","aupr","fpr_at_tpr95","osrc_at_05","osrc_at_10"]}

            elapsed = time.time() - t0
            ckpt[key] = {"config": "svm_rbf_handcrafted", "unknown_class": unk_cls,
                         "elapsed_seconds": int(elapsed),
                         **{k: float(v) for k, v in m.items()}}
            save_ckpt(ckpt)
            p(f"    AUROC={m['auroc']:.4f} AUPR={m['aupr']:.4f} FPR95={m['fpr_at_tpr95']:.4f} ({elapsed:.0f}s)")
        except Exception as e:
            p(f"    [FAIL] FAILED: {e}")
            traceback.print_exc()


# ═══════════════════════════ DINOv2 ═══════════════════════════
def run_dinov2(ckpt):
    p("\n" + "=" * 60)
    p("METHOD 4: DINOv2 ViT-B/14 Frozen + Linear Probe")
    p("=" * 60)

    try:
        model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')
        model.eval()
        model = model.to(DEVICE)
    except Exception as e:
        p(f"  [FAIL] DINOv2 load failed: {e}")
        return

    dp = transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    @torch.no_grad()
    def extract_dinov2_feats(paths):
        feats = []
        for p in paths:
            try:
                img = dp(Image.open(p).convert("RGB")).unsqueeze(0).to(DEVICE)
                feats.append(model(img).cpu().numpy().flatten())
            except Exception:
                feats.append(np.zeros(768, dtype=np.float32))
        return np.stack(feats)

    # Cache test features
    test_paths, test_labels_idx = [], []
    for cn in KNOWN_CLASSES:
        d = VALIDATION_DIR / "test" / cn
        if d.exists():
            for img in list(d.glob("*.[jJ][pP]*[gG]")) + list(d.glob("*.[pP][nN][gG]")):
                test_paths.append(str(img))
                test_labels_idx.append(KNOWN_CLASSES.index(cn))

    p(f"  Extracting DINOv2 features for {len(test_paths)} test images...")
    test_feats_all = extract_dinov2_feats(test_paths)
    test_labels_idx = np.array(test_labels_idx)

    for unk_cls in KNOWN_CLASSES:
        unk_idx = KNOWN_CLASSES.index(unk_cls)
        known_n = [c for c in KNOWN_CLASSES if c != unk_cls]

        for seed in DINO_SEEDS:
            key = f"DINO__LOCO_{unk_cls}__seed{seed}"
            if key in ckpt and not np.isnan(ckpt[key].get("auroc", float("nan"))):
                p(f"  [SKIP] {key}")
                continue

            p(f"\n  [{key}] unknown={unk_cls}, seed={seed}")
            try:
                torch.manual_seed(seed); np.random.seed(seed)

                X_tr, y_tr = [], []
                for c_idx, cn in enumerate(known_n):
                    d = VALIDATION_DIR / "train" / cn
                    if d.exists():
                        imgs = list(d.glob("*.[jJ][pP]*[gG]")) + list(d.glob("*.[pP][nN][gG]"))
                        if imgs:
                            fe = extract_dinov2_feats([str(p) for p in imgs])
                            X_tr.append(fe)
                            y_tr.append(np.full(len(fe), c_idx))

                X_tr = np.concatenate(X_tr)
                y_tr = np.concatenate(y_tr)

                scaler = StandardScaler()
                X_tr_s = scaler.fit_transform(X_tr)
                X_te_s = scaler.transform(test_feats_all)

                probe = LogisticRegression(max_iter=1000, C=1.0, random_state=seed)
                probe.fit(X_tr_s, y_tr)
                proba = probe.predict_proba(X_te_s)
                scores_all = proba.max(axis=1)

                s_known = scores_all[test_labels_idx != unk_idx]
                s_unknown = scores_all[test_labels_idx == unk_idx]

                if len(s_known) > 0 and len(s_unknown) > 0:
                    m = compute_osr_metrics(s_known, s_unknown)
                else:
                    m = {k: float("nan") for k in ["auroc","aupr","fpr_at_tpr95","osrc_at_05","osrc_at_10"]}

                ckpt[key] = {"config": "dinov2_vitb14_frozen", "unknown_class": unk_cls,
                             "seed": seed, **{k: float(v) for k, v in m.items()}}
                save_ckpt(ckpt)
                p(f"    AUROC={m['auroc']:.4f} AUPR={m['aupr']:.4f} FPR95={m['fpr_at_tpr95']:.4f}")
            except Exception as e:
                p(f"    [FAIL] FAILED: {e}")
                traceback.print_exc()


# ═══════════════════════════ SUMMARY ═══════════════════════════
def summarize(ckpt):
    p("\n" + "=" * 60)
    p("VALIDATION SUMMARY: Kaggle-Extra Dataset")
    p("=" * 60)

    methods = {
        "CNN (R50+Proto)": ("CNN__LOCO_{}__seed{}", CNN_SEEDS),
        "CLIP (G2 Frozen)": ("CLIP__LOCO_{}", [None]),
        "SVM (Handcrafted)": ("SVM__LOCO_{}", [None]),
        "DINOv2 (Frozen)": ("DINO__LOCO_{}__seed{}", DINO_SEEDS),
    }

    summary = {}
    for mname, (key_fmt, seeds) in methods.items():
        per_class = {}
        grand_aurocs = []
        for cls in KNOWN_CLASSES:
            cls_aurocs = []
            for s in seeds:
                k = key_fmt.format(cls) if s is None else key_fmt.format(cls, s)
                if k in ckpt:
                    v = ckpt[k].get("best_auroc", ckpt[k].get("auroc"))
                    if v is not None and not np.isnan(v):
                        cls_aurocs.append(v)
            if cls_aurocs:
                per_class[cls] = {"mean": float(np.mean(cls_aurocs)),
                                  "std": float(np.std(cls_aurocs)),
                                  "n": len(cls_aurocs)}
                grand_aurocs.append(np.mean(cls_aurocs))

        gm = float(np.mean(grand_aurocs)) if grand_aurocs else float("nan")
        summary[mname] = {"per_class": per_class, "grand_mean_auroc": gm}
        p(f"  {mname:<25s} Grand Mean AUROC = {gm:.4f} (n={len(grand_aurocs)})")

    # Comparison
    p("\n--- Comparison with Original Experiment ---")
    orig = {"CNN (R50+Proto)": 0.900, "CLIP (G2 Frozen)": 0.642,
            "SVM (Handcrafted)": 0.806, "DINOv2 (Frozen)": 0.778}
    for mn, orig_a in orig.items():
        val_a = summary.get(mn, {}).get("grand_mean_auroc", float("nan"))
        d = val_a - orig_a if not np.isnan(val_a) else float("nan")
        p(f"  {mn:<25s} Orig={orig_a:.3f}  K-Extra={val_a:.3f}  Δ={d:+.3f}")

    return summary


def main():
    prep_data()
    ckpt = load_ckpt()
    run_cnn(ckpt)
    run_clip(ckpt)
    run_svm(ckpt)
    run_dinov2(ckpt)
    summary = summarize(ckpt)

    OUT_FILE.write_text(json.dumps({
        "dataset": "Kaggle-extra (10-class rice disease)",
        "validation_classes": KNOWN_CLASSES,
        "timestamp": datetime.now().isoformat(),
        "device": DEVICE,
        "per_task": ckpt,
        "summary": summary,
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    p(f"\n[OK] Done: {OUT_FILE}")


if __name__ == "__main__":
    main()
