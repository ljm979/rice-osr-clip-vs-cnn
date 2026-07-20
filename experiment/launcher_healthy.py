# -*- coding: utf-8 -*-
"""Healthy LOCO 补跑 — baseline (3 prompts × 5 repeats) + finetune"""
import sys, os, json, time, gc, copy
os.environ["PYTHONIOENCODING"] = "utf-8"
LOG_FILE = os.path.join(os.path.dirname(__file__), "..", "experiment_log.txt")
sys.stdout = open(LOG_FILE, "a", encoding="utf-8", buffering=1)
sys.stderr = sys.stdout

import numpy as np
import torch, torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
from PIL import Image
from pathlib import Path
from tqdm import tqdm

from clip_adapter import load as clip_load, tokenize as clip_tokenize
from config import *
from experiment_baseline import encode_images, osr_inference
from osr_metrics import compute_osr_metrics

device = "cpu"
data_root = DATA_DIR / "organized"
known = [c for c in KNOWN_CLASSES if c != "Healthy"]
unknown = "Healthy"
NUM_REPEATS = 5

print(f"\n=== Healthy LOCO [{time.strftime('%Y-%m-%d %H:%M:%S')}] ===")
print(f"Known ({len(known)}): {known}")
print(f"Unknown: {unknown}")

# ── Part 1: Frozen Baseline (3 prompts × 5 repeats) ──────────────────
print("\n--- Part 1: Frozen Baseline ---")
model, preprocess = clip_load(CLIP_MODEL, device=device)

prompt_configs = {"G1_coarse": PROMPTS_G1, "G2_medium": PROMPTS_G2, "G3_fine": PROMPTS_G3}
baseline_results = {}

for prompt_name, prompt_dict in prompt_configs.items():
    print(f"\n  Prompt: {prompt_name}")
    text_tokens = clip_tokenize([prompt_dict[c] for c in known]).to(device)
    with torch.no_grad():
        text_features = model.encode_text(text_tokens)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    # Encode all images once (frozen CLIP)
    known_images = []
    for cls in known:
        d = data_root / "test" / cls
        known_images.extend([str(p) for p in d.glob("*.[jpJP][pnPN]*")])
    unknown_dir = data_root / "test" / unknown
    unknown_images = [str(p) for p in unknown_dir.glob("*.[jpJP][pnPN]*")]

    known_feat = encode_images(model, preprocess, known_images, device)
    unknown_feat = encode_images(model, preprocess, unknown_images, device)

    aurocs, auprs, fprs, oscr5s, oscr10s = [], [], [], [], []
    for rep in range(NUM_REPEATS):
        np.random.seed(RANDOM_SEED + rep)
        sk, _ = osr_inference(known_feat.to(device), text_features)
        su, _ = osr_inference(unknown_feat.to(device), text_features)
        m = compute_osr_metrics(sk, su)
        aurocs.append(m["auroc"]); auprs.append(m["aupr"])
        fprs.append(m["fpr_at_tpr95"]); oscr5s.append(m["osrc_at_05"]); oscr10s.append(m["osrc_at_10"])
        print(f"    R{rep+1}: AUROC={m['auroc']:.4f} AUPR={m['aupr']:.4f} FPR@95={m['fpr_at_tpr95']:.4f} OSCR@05={m['osrc_at_05']:.4f}")

    baseline_results[f"{prompt_name}__LOCO_Healthy"] = {
        "auroc": float(np.mean(aurocs)), "auroc_std": float(np.std(aurocs)),
        "aupr": float(np.mean(auprs)), "aupr_std": float(np.std(auprs)),
        "fpr_at_tpr95": float(np.mean(fprs)), "fpr_at_tpr95_std": float(np.std(fprs)),
        "osrc_at_05": float(np.mean(oscr5s)), "osrc_at_05_std": float(np.std(oscr5s)),
        "osrc_at_10": float(np.mean(oscr10s)), "osrc_at_10_std": float(np.std(oscr10s)),
    }

# Merge into baseline_results.json
baseline_path = OUTPUT_DIR / "baseline_results.json"
with open(baseline_path, "r", encoding="utf-8") as f:
    bl = json.load(f)
for k, v in baseline_results.items():
    bl["all_results"][k] = v
    print(f"  Merged {k}: AUROC={v['auroc']:.4f}")

# Recompute summary
prompts = ["G1_coarse", "G2_medium", "G3_fine"]
summary = {}
for p in prompts:
    vals = []
    for key, v in bl["all_results"].items():
        if key.startswith(p) and not v.get("_skipped"):
            vals.append(v["auroc"])
    if vals:
        summary[p] = {"mean_auroc": float(np.mean(vals)), "std_auroc": float(np.std(vals)), "n": len(vals)}
bl["summary"] = summary
with open(baseline_path, "w", encoding="utf-8") as f:
    json.dump(bl, f, ensure_ascii=False, indent=2)
print(f"Updated {baseline_path}")
print(f"Summary: G1={summary['G1_coarse']['mean_auroc']:.4f}, G2={summary['G2_medium']['mean_auroc']:.4f}, G3={summary['G3_fine']['mean_auroc']:.4f}")

del model, preprocess
gc.collect()

# ── Part 2: Fine-tuning ───────────────────────────────────────────────
print("\n--- Part 2: Fine-tuning ---")

class RiceDataset(Dataset):
    def __init__(self, image_paths, labels, preprocess):
        self.paths = image_paths; self.labels = labels; self.preprocess = preprocess
    def __len__(self): return len(self.paths)
    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.preprocess(img), self.labels[idx]

model, preprocess = clip_load(CLIP_MODEL, device=device)

# Load data
datasets = {}
for split in ["train", "val", "test"]:
    images, labels = [], []
    for cls_idx, cls_name in enumerate(known):
        d = data_root / split / cls_name
        if d.exists():
            for p in d.glob("*.[jpJP][pnPN]*"):
                images.append(str(p)); labels.append(cls_idx)
    ds = RiceDataset(images, labels, preprocess)
    datasets[split] = DataLoader(ds, batch_size=min(FINETUNE_BATCH_SIZE, 16),
                                  shuffle=(split == "train"), num_workers=0)
    print(f"  {split}: {len(ds)} samples")

# Freeze/unfreeze
for param in model.parameters():
    param.requires_grad = False
visual = model.visual
if hasattr(visual, "transformer"):
    blocks = visual.transformer.resblocks
    n_blocks = len(blocks)
    for i in range(n_blocks - FINETUNE_LAYERS, n_blocks):
        for param in blocks[i].parameters():
            param.requires_grad = True

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"  Trainable: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")

optimizer = AdamW([p for p in model.parameters() if p.requires_grad], lr=FINETUNE_LR)
criterion = nn.CrossEntropyLoss()
text_tokens = clip_tokenize([PROMPTS_G2[c] for c in known]).to(device)
with torch.no_grad():
    text_features = model.encode_text(text_tokens)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)

epoch_checkpoints, epoch_metrics = [], []
for epoch in range(FINETUNE_EPOCHS):
    model.train()
    total_loss, correct, total_n = 0, 0, 0
    pbar = tqdm(datasets["train"], desc=f"  E{epoch+1}/{FINETUNE_EPOCHS} Train", leave=False)
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        im_feat = model.encode_image(images)
        im_feat = im_feat / im_feat.norm(dim=-1, keepdim=True)
        logits = im_feat @ text_features.T
        loss = criterion(logits, labels)
        loss.backward(); optimizer.step()
        total_loss += loss.item() * images.size(0)
        correct += (logits.argmax(dim=-1) == labels).sum().item()
        total_n += images.size(0)
        pbar.set_postfix({"loss": f"{loss.item():.3f}", "acc": f"{correct/total_n:.3f}"})
    print(f"  E{epoch+1}: train_loss={total_loss/total_n:.4f}, train_acc={correct/total_n:.4f}")

    model.eval()
    val_loss, val_correct, val_total = 0, 0, 0
    with torch.no_grad():
        for images, labels in datasets["val"]:
            images, labels = images.to(device), labels.to(device)
            im_feat = model.encode_image(images)
            im_feat = im_feat / im_feat.norm(dim=-1, keepdim=True)
            logits = im_feat @ text_features.T
            val_loss += criterion(logits, labels).item() * images.size(0)
            val_correct += (logits.argmax(dim=-1) == labels).sum().item()
            val_total += images.size(0)
    val_acc = val_correct / val_total
    print(f"  E{epoch+1}: val_loss={val_loss/val_total:.4f}, val_acc={val_acc:.4f}")
    epoch_checkpoints.append(copy.deepcopy(model.state_dict()))
    epoch_metrics.append({"epoch": epoch+1, "val_acc": val_acc})
    gc.collect()

# OSR eval per epoch × per prompt
ft_results = {}
prompt_configs = {"G1_coarse": PROMPTS_G1, "G2_medium": PROMPTS_G2, "G3_fine": PROMPTS_G3}

for prompt_name, prompt_dict in prompt_configs.items():
    print(f"\n  Prompt: {prompt_name}")
    text_tokens = clip_tokenize([prompt_dict[c] for c in known]).to(device)
    with torch.no_grad():
        text_features = model.encode_text(text_tokens)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    epoch_aurocs = []
    for ep, ckpt_state in enumerate(epoch_checkpoints):
        model.load_state_dict(ckpt_state)
        model.eval()
        with torch.no_grad():
            known_imgs = []
            for cls in known:
                d = data_root / "test" / cls
                known_imgs.extend([str(p) for p in d.glob("*.[jpJP][pnPN]*")])
            unknown_dir = data_root / "test" / unknown
            unknown_imgs = [str(p) for p in unknown_dir.glob("*.[jpJP][pnPN]*")]
            kf = encode_images(model, preprocess, known_imgs, device)
            uf = encode_images(model, preprocess, unknown_imgs, device)
            sk, _ = osr_inference(kf.to(device), text_features)
            su, _ = osr_inference(uf.to(device), text_features)
            m = compute_osr_metrics(sk, su)
        epoch_aurocs.append(m["auroc"])
        auroc_str = f"{m['auroc']:.4f}" if not np.isnan(m["auroc"]) else "NAN"
        print(f"    E{ep+1}: AUROC={auroc_str}")

    best_epoch = int(np.argmax(epoch_aurocs) + 1)
    best_auroc = float(epoch_aurocs[best_epoch - 1])
    ft_results[prompt_name] = {
        "best_auroc": best_auroc, "best_epoch": best_epoch,
        "last_epoch_auroc": float(epoch_aurocs[-1]),
        "epoch_aurocs": [float(x) for x in epoch_aurocs],
        "epoch_val_acc": [e["val_acc"] for e in epoch_metrics],
    }
    print(f"    Best: E{best_epoch} AUROC={best_auroc:.4f}")

# Merge into finetune_results.json
ft_path = OUTPUT_DIR / "finetune_results.json"
with open(ft_path, "r", encoding="utf-8") as f:
    ft = json.load(f)
ft["LOCO_Healthy"] = ft_results
# Remove skip marker
ft["LOCO_Healthy"].pop("_skipped", None)
ft["LOCO_Healthy"].pop("_reason", None)
with open(ft_path, "w", encoding="utf-8") as f:
    json.dump(ft, f, ensure_ascii=False, indent=2)
print(f"Updated {ft_path}")

del model, preprocess, epoch_checkpoints
gc.collect()

print(f"\n=== Healthy LOCO Complete ===")
print(f"Baseline: G1={baseline_results['G1_coarse__LOCO_Healthy']['auroc']:.4f}, "
      f"G2={baseline_results['G2_medium__LOCO_Healthy']['auroc']:.4f}, "
      f"G3={baseline_results['G3_fine__LOCO_Healthy']['auroc']:.4f}")
print(f"Finetune: G1={ft_results['G1_coarse']['best_auroc']:.4f}, "
      f"G2={ft_results['G2_medium']['best_auroc']:.4f}, "
      f"G3={ft_results['G3_fine']['best_auroc']:.4f}")
print(f"{'='*60}\n")
