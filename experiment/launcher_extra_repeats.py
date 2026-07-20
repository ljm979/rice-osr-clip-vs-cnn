# -*- coding: utf-8 -*-
"""补跑 Bacterial_Blight & Tungro 额外 repeats (R3, R4)，写入已有 checkpoint"""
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

CHECKPOINT_FILE = OUTPUT_DIR / "finetune_repeats_checkpoint_extra.json"
OUT_FILE = OUTPUT_DIR / "finetune_results_repeats.json"
# Only run these LOCOs, repeats 3 and 4
TARGET_LOCOS = ["Bacterial_Blight", "Tungro"]
EXTRA_REPEATS = [3, 4]  # seeds: 342, 442


class RiceDataset(Dataset):
    def __init__(self, image_paths, labels, preprocess):
        self.paths = image_paths; self.labels = labels; self.preprocess = preprocess
    def __len__(self): return len(self.paths)
    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.preprocess(img), self.labels[idx]


def load_data(data_root, known_classes, preprocess, batch_size=16):
    datasets = {}
    for split in ["train", "val", "test"]:
        images, labels = [], []
        for cls_idx, cls_name in enumerate(known_classes):
            cls_dir = data_root / split / cls_name
            if cls_dir.exists():
                for img_path in cls_dir.glob("*.[jpJP][pnPN]*"):
                    images.append(str(img_path)); labels.append(cls_idx)
        ds = RiceDataset(images, labels, preprocess)
        datasets[split] = DataLoader(ds, batch_size=batch_size, shuffle=(split == "train"),
                                     num_workers=0, pin_memory=False)
        print(f"  {split}: {len(ds)} samples")
    return datasets


def finetune_model(model, preprocess, train_loader, val_loader, known_classes,
                   epochs=FINETUNE_EPOCHS, lr=FINETUNE_LR, device="cpu"):
    device = torch.device(device); model = model.to(device)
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
    n_total = sum(p.numel() for p in model.parameters())
    print(f"  Trainable: {n_trainable:,} / {n_total:,} ({100*n_trainable/n_total:.1f}%)")
    optimizer = AdamW(trainable_params, lr=lr)
    criterion = nn.CrossEntropyLoss()
    prompt_dict = PROMPTS_G2
    text_tokens = clip_tokenize([prompt_dict[c] for c in known_classes]).to(device)
    with torch.no_grad():
        text_features = model.encode_text(text_tokens)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    epoch_checkpoints, epoch_metrics = [], []
    for epoch in range(epochs):
        model.train()
        total_loss, correct, total = 0, 0, 0
        pbar = tqdm(train_loader, desc=f"  E{epoch+1}/{epochs} Train", leave=False)
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            image_features = model.encode_image(images)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            logits = image_features @ text_features.T
            loss = criterion(logits, labels)
            loss.backward(); optimizer.step()
            total_loss += loss.item() * images.size(0)
            correct += (logits.argmax(dim=-1) == labels).sum().item()
            total += images.size(0)
            pbar.set_postfix({"loss": f"{loss.item():.3f}", "acc": f"{correct/total:.3f}"})
        train_loss = total_loss / total; train_acc = correct / total
        print(f"  E{epoch+1}: train_loss={train_loss:.4f}, train_acc={train_acc:.4f}")
        model.eval()
        val_loss, val_correct, val_total = 0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                image_features = model.encode_image(images)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                logits = image_features @ text_features.T
                val_loss += criterion(logits, labels).item() * images.size(0)
                val_correct += (logits.argmax(dim=-1) == labels).sum().item()
                val_total += images.size(0)
        val_loss = val_loss / val_total; val_acc = val_correct / val_total
        print(f"  E{epoch+1}: val_loss={val_loss:.4f}, val_acc={val_acc:.4f}")
        epoch_checkpoints.append(copy.deepcopy(model.state_dict()))
        epoch_metrics.append({"epoch": epoch+1, "train_loss": train_loss,
                              "train_acc": train_acc, "val_loss": val_loss, "val_acc": val_acc})
        gc.collect()
    return epoch_checkpoints, epoch_metrics


@torch.no_grad()
def evaluate_finetuned(model, preprocess, text_features, known_classes,
                       unknown_class, data_root, device, seed=None):
    if seed is not None:
        np.random.seed(seed)
    known_images, unknown_images = [], []
    for cls in known_classes:
        cls_dir = data_root / "test" / cls
        if cls_dir.exists():
            known_images.extend([str(p) for p in cls_dir.glob("*.[jpJP][pnPN]*")])
    unknown_dir = data_root / "test" / unknown_class
    if unknown_dir.exists():
        unknown_images = [str(p) for p in unknown_dir.glob("*.[jpJP][pnPN]*")]
    known_feat = encode_images(model, preprocess, known_images, device)
    unknown_feat = encode_images(model, preprocess, unknown_images, device)
    if known_feat is None or unknown_feat is None:
        return {"auroc": float("nan")}
    scores_known, _ = osr_inference(known_feat.to(device), text_features)
    scores_unknown, _ = osr_inference(unknown_feat.to(device), text_features)
    return compute_osr_metrics(scores_known, scores_unknown)


def load_extra_checkpoint():
    if CHECKPOINT_FILE.exists():
        with open(CHECKPOINT_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def save_extra_checkpoint(ckpt):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(CHECKPOINT_FILE, "w", encoding="utf-8") as f:
        json.dump(ckpt, f, ensure_ascii=False, indent=2)


# ── Main ─────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"=== Extra Repeats: BB & Tungro R3,R4 [{time.strftime('%Y-%m-%d %H:%M:%S')}] ===")
print(f"{'='*60}")

device = "cpu"
data_root = DATA_DIR / "organized"

prompt_configs = {"G1_coarse": PROMPTS_G1, "G2_medium": PROMPTS_G2, "G3_fine": PROMPTS_G3}

ckpt = load_extra_checkpoint()

# Build task list
tasks = []
for held_out in TARGET_LOCOS:
    known = [c for c in KNOWN_CLASSES if c != held_out]
    loco = {"name": f"LOCO_{held_out}", "known": known, "unknown": held_out}
    for r in EXTRA_REPEATS:
        key = f"LOCO_{held_out}_R{r}"
        if key not in ckpt:
            tasks.append((loco, r))

print(f"Tasks: {[(t[0]['name'], f'R{t[1]}') for t in tasks]}")
print()

for task_idx, (loco, repeat_idx) in enumerate(tasks):
    name = loco["name"]
    repeat_seed = RANDOM_SEED + repeat_idx * 100
    torch.manual_seed(repeat_seed)
    np.random.seed(repeat_seed)

    print(f"\n{'='*60}")
    print(f"[{task_idx+1}/{len(tasks)}] {name} R{repeat_idx} (seed={repeat_seed})")
    print(f"{'='*60}")

    print(f"Loading CLIP {CLIP_MODEL}...")
    model, preprocess = clip_load(CLIP_MODEL, device=device)

    print("Loading data...")
    datasets = load_data(data_root, loco["known"], preprocess, batch_size=min(FINETUNE_BATCH_SIZE, 16))

    t0 = time.time()
    checkpoints, epoch_info = finetune_model(
        model, preprocess, datasets["train"], datasets["val"],
        loco["known"], epochs=FINETUNE_EPOCHS, lr=FINETUNE_LR, device=device,
    )
    ft_time = time.time() - t0
    print(f"Fine-tuning done in {ft_time:.0f}s")

    repeat_results = {}
    for prompt_name, prompt_dict in prompt_configs.items():
        print(f"\n  Prompt: {prompt_name}")
        text_tokens = clip_tokenize([prompt_dict[c] for c in loco["known"]]).to(device)
        with torch.no_grad():
            text_features = model.encode_text(text_tokens)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        epoch_aurocs = []
        for ep, ckpt_state in enumerate(checkpoints):
            model.load_state_dict(ckpt_state)
            model.eval()
            metrics = evaluate_finetuned(
                model, preprocess, text_features,
                loco["known"], loco["unknown"],
                data_root, device, seed=repeat_seed + ep
            )
            epoch_aurocs.append(metrics["auroc"])
            auroc_str = f"{metrics['auroc']:.4f}" if not np.isnan(metrics["auroc"]) else "NAN"
            print(f"    E{ep+1}: AUROC={auroc_str}")

        best_epoch = int(np.argmax(epoch_aurocs) + 1)
        best_auroc = float(epoch_aurocs[best_epoch - 1])
        repeat_results[prompt_name] = {
            "best_auroc": best_auroc, "best_epoch": best_epoch,
            "last_epoch_auroc": float(epoch_aurocs[-1]),
            "epoch_aurocs": [float(x) for x in epoch_aurocs],
            "epoch_val_acc": [e["val_acc"] for e in epoch_info],
        }
        print(f"    Best: E{best_epoch} AUROC={best_auroc:.4f}")

    # Save to extra checkpoint
    ckpt[f"{name}_R{repeat_idx}"] = repeat_results
    save_extra_checkpoint(ckpt)

    del model, preprocess, checkpoints
    gc.collect()

    print(f"\n[{task_idx+1}/{len(tasks)}] Done: {name} R{repeat_idx}")

# ── All done — merge into existing results and reaggregate ──────────
print(f"\n{'='*60}")
print("Extra repeats complete! Merging & reaggregating...")
print(f"{'='*60}")

# Load existing results
with open(OUT_FILE, "r", encoding="utf-8") as f:
    existing = json.load(f)

# Merge extra repeats
for loco_name_raw in TARGET_LOCOS:
    loco_key = f"LOCO_{loco_name_raw}"
    if loco_key not in existing:
        continue
    for r in EXTRA_REPEATS:
        key = f"LOCO_{loco_name_raw}_R{r}"
        if key not in ckpt:
            print(f"  WARN: missing {key}")
            continue
        extra_data = ckpt[key]
        for prompt in prompt_configs:
            best_aurocs = existing[loco_key][prompt]["best_aurocs"]
            best_aurocs.append(extra_data[prompt]["best_auroc"])
            existing[loco_key][prompt]["best_auroc_mean"] = float(np.mean(best_aurocs))
            existing[loco_key][prompt]["best_auroc_std"] = float(np.std(best_aurocs, ddof=1))

    # Print updated
    print(f"\n  {loco_key} (n={len(existing[loco_key]['G1_coarse']['best_aurocs'])}):")
    for prompt in prompt_configs:
        d = existing[loco_key][prompt]
        aurocs_str = ", ".join(f"{v:.4f}" for v in d["best_aurocs"])
        print(f"    {prompt}: {d['best_auroc_mean']:.4f}±{d['best_auroc_std']:.4f}  [{aurocs_str}]")

# Save updated
with open(OUT_FILE, "w", encoding="utf-8") as f:
    json.dump(existing, f, ensure_ascii=False, indent=2)
print(f"\nSaved updated: {OUT_FILE}")

# Cleanup
if CHECKPOINT_FILE.exists():
    CHECKPOINT_FILE.unlink()
print(f"\n=== ALL EXTRA REPEATS DONE ===")
print(f"{'='*60}\n")
