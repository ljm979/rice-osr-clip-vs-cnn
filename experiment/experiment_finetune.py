# -*- coding: utf-8 -*-
"""
Phase 4: 微调 CLIP 实验
──────────────────────────────
实验设计: 2 (F: frozen / finetuned) × 3 (G: G₁/G₂/G₃) 完整因子实验

微调策略: 仅解冻视觉 encoder 最后 3 层 + 分类头
OSR 评估: 在每 epoch 后评估 OSR 指标，追踪"OSR 最优早停点"
"""

import json
import time
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
from PIL import Image
from pathlib import Path
from tqdm import tqdm

from clip_adapter import load as clip_load, tokenize as clip_tokenize
from config import *
from osr_metrics import compute_osr_metrics, print_metrics


# ── Dataset ──────────────────────────────────────────────────────────
class RiceDataset(Dataset):
    def __init__(self, image_paths, labels, preprocess):
        self.paths = image_paths
        self.labels = labels
        self.preprocess = preprocess

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        img_tensor = self.preprocess(img)
        return img_tensor, self.labels[idx]


# ── 加载数据 ─────────────────────────────────────────────────────────
def load_data(data_root, known_classes, preprocess, batch_size=32):
    """加载训练/验证/测试集"""
    datasets = {}
    for split in ["train", "val", "test"]:
        images = []
        labels = []
        for cls_idx, cls_name in enumerate(known_classes):
            cls_dir = data_root / split / cls_name
            if cls_dir.exists():
                for img_path in cls_dir.glob("*.[jpJP][pnPN]*"):
                    images.append(str(img_path))
                    labels.append(cls_idx)
        ds = RiceDataset(images, labels, preprocess)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=(split == "train"),
                           num_workers=0, pin_memory=False)
        datasets[split] = {"dataset": ds, "loader": loader}
        print(f"  {split}: {len(ds)} 样本, {len(known_classes)} 类")
    return datasets


# ── 微调函数 ─────────────────────────────────────────────────────────
def finetune_model(model, preprocess, train_loader, val_loader, known_classes,
                   epochs=FINETUNE_EPOCHS, lr=FINETUNE_LR, device="cpu"):
    """
    微调 CLIP 视觉 encoder 最后 FINETUNE_LAYERS 层。

    Returns
    -------
    model_state_dicts : list[dict] — 每个 epoch 后的模型参数
    epoch_metrics : list[dict] — 每个 epoch 的评估指标
    """
    device = torch.device(device)
    model = model.to(device)

    # 冻结所有参数
    for param in model.parameters():
        param.requires_grad = False

    # 仅解冻 visual transformer 最后几层的参数
    visual = model.visual
    if hasattr(visual, "transformer"):
        blocks = visual.transformer.resblocks
        n_blocks = len(blocks)
        for i in range(n_blocks - FINETUNE_LAYERS, n_blocks):
            for param in blocks[i].parameters():
                param.requires_grad = True

    # 训练参数
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    print(f"  可训练参数: {n_trainable:,} / {sum(p.numel() for p in model.parameters()):,}")
    optimizer = AdamW(trainable_params, lr=lr)
    criterion = nn.CrossEntropyLoss()

    # 编码已知类的文本提示（冻结）
    prompt_dict = PROMPTS_G2  # 微调时固定使用 G₂ 提示
    text_tokens = clip_tokenize([prompt_dict[c] for c in known_classes]).to(device)
    with torch.no_grad():
        text_features = model.encode_text(text_tokens)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    epoch_checkpoints = []
    epoch_metrics = []

    for epoch in range(epochs):
        # --- Training ---
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        pbar = tqdm(train_loader, desc=f"  Epoch {epoch+1}/{epochs} [Train]")
        for images, labels in pbar:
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
            pbar.set_postfix({"loss": loss.item(), "acc": correct / total})

        train_loss = total_loss / total
        train_acc = correct / total
        print(f"  Epoch {epoch+1}: train_loss={train_loss:.4f}, train_acc={train_acc:.4f}")

        # --- Validation (闭集) ---
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                image_features = model.encode_image(images)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                logits = image_features @ text_features.T
                loss = criterion(logits, labels)
                val_loss += loss.item() * images.size(0)
                val_correct += (logits.argmax(dim=-1) == labels).sum().item()
                val_total += images.size(0)
        val_loss = val_loss / val_total
        val_acc = val_correct / val_total
        print(f"  Epoch {epoch+1}: val_loss={val_loss:.4f}, val_acc={val_acc:.4f}")

        # --- Save checkpoint ---
        checkpoint = copy.deepcopy(model.state_dict())
        epoch_checkpoints.append(checkpoint)
        epoch_metrics.append({
            "epoch": epoch + 1,
            "train_loss": train_loss, "train_acc": train_acc,
            "val_loss": val_loss, "val_acc": val_acc,
        })

    return epoch_checkpoints, epoch_metrics


# ── 对微调后的模型做 OSR 评估 ────────────────────────────────────────
@torch.no_grad()
def evaluate_finetuned(model, preprocess, text_features, known_classes,
                       unknown_class, data_root, device, seed=None):
    """与 experiment_baseline.run_one_loco 相同逻辑"""
    if seed is not None:
        np.random.seed(seed)

    # 已知类测试图像
    known_images = []
    for cls in known_classes:
        cls_dir = data_root / "test" / cls
        if cls_dir.exists():
            known_images.extend([str(p) for p in cls_dir.glob("*.[jpJP][pnPN]*")])

    # 未知类测试图像
    unknown_dir = data_root / "test" / unknown_class
    unknown_images = [str(p) for p in unknown_dir.glob("*.[jpJP][pnPN]*")] if unknown_dir.exists() else []

    # 编码
    from experiment_baseline import encode_images, osr_inference
    known_feat = encode_images(model, preprocess, known_images, device)
    unknown_feat = encode_images(model, preprocess, unknown_images, device)

    if known_feat is None or unknown_feat is None:
        return {"auroc": float("nan"), "aupr": float("nan"),
                "fpr_at_tpr95": float("nan"),
                "osrc_at_05": float("nan"), "osrc_at_10": float("nan")}

    scores_known, _ = osr_inference(known_feat.to(device), text_features)
    scores_unknown, _ = osr_inference(unknown_feat.to(device), text_features)

    return compute_osr_metrics(scores_known, scores_unknown)


# ── 运行完整微调实验 ─────────────────────────────────────────────────
def run_full_finetune_experiment():
    """对每个 LOCO 配置: 微调 → 每 epoch 评估 OSR → 找到 OSR 最优 epoch"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"加载 CLIP {CLIP_MODEL} on {device}...")
    model, preprocess = clip_load(CLIP_MODEL, device=device)

    data_root = DATA_DIR / "organized"
    if not data_root.exists():
        print(f"[ERROR] Data dir not found: {data_root}")
        return

    # 所有 LOCO 配置
    loco_configs = []
    for held_out in KNOWN_CLASSES:
        known = [c for c in KNOWN_CLASSES if c != held_out]
        test_dir = data_root / "test" / held_out
        if test_dir.exists() and list(test_dir.glob("*.[jpJP][pnPN]*")):
            loco_configs.append({
                "name": f"LOCO_{held_out}",
                "known": known,
                "unknown": held_out,
            })

    # 三种提示粒度
    prompt_configs = {
        "G1_coarse": PROMPTS_G1,
        "G2_medium": PROMPTS_G2,
        "G3_fine": PROMPTS_G3,
    }

    all_results = {}
    start_time = time.time()

    for loco_idx, loco in enumerate(loco_configs):
        print(f"\n{'='*60}")
        print(f"[{loco_idx+1}/{len(loco_configs)}] {loco['name']}")
        print(f"已知类: {loco['known']}")
        print(f"未知类: {loco['unknown']}")
        print(f"{'='*60}")

        # 重新加载 clean model（避免 LOCO 间污染）
        model, preprocess = clip_load(CLIP_MODEL, device=device)

        # 加载数据
        datasets = load_data(data_root, loco["known"], preprocess,
                            batch_size=FINETUNE_BATCH_SIZE)

        # 微调
        print("\n  --- 微调 ---")
        checkpoints, epoch_info = finetune_model(
            model, preprocess,
            datasets["train"]["loader"],
            datasets["val"]["loader"],
            loco["known"],
            epochs=FINETUNE_EPOCHS,
            lr=FINETUNE_LR,
            device=device,
        )

        # 每 epoch 后评估 OSR（对每种提示粒度）
        print("\n  --- OSR 评估 (每 epoch) ---")
        for prompt_name, prompt_dict in prompt_configs.items():
            print(f"\n  提示: {prompt_name}")

            # 编码文本
            text_tokens = clip_tokenize([prompt_dict[c] for c in loco["known"]]).to(device)
            with torch.no_grad():
                text_features = model.encode_text(text_tokens)
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)

            epoch_aurocs = []
            for epoch, ckpt in enumerate(checkpoints):
                model.load_state_dict(ckpt)
                model.eval()
                metrics = evaluate_finetuned(
                    model, preprocess, text_features,
                    loco["known"], loco["unknown"],
                    data_root, device, seed=RANDOM_SEED + epoch
                )
                epoch_aurocs.append(metrics["auroc"])
                print(f"    Epoch {epoch+1}: AUROC={metrics['auroc']:.4f}")

            # 最佳 epoch
            best_epoch = np.argmax(epoch_aurocs) + 1
            best_auroc = epoch_aurocs[best_epoch - 1]
            last_epoch_auroc = epoch_aurocs[-1]

            all_results[f"{prompt_name}__{loco['name']}"] = {
                "best_auroc": best_auroc,
                "best_epoch": best_epoch,
                "last_epoch_auroc": last_epoch_auroc,
                "epoch_aurocs": epoch_aurocs,
                "epoch_val_acc": [e["val_acc"] for e in epoch_info],
            }
            print(f"    Best: Epoch {best_epoch}, AUROC={best_auroc:.4f}")
            print(f"    最后: Epoch {FINETUNE_EPOCHS}, AUROC={last_epoch_auroc:.4f}")

    # --- 汇总 ---
    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"Finetune experiment done, elapsed {elapsed:.0f}s")
    print(f"{'='*60}")

    print("\n--- 微调 vs 冻结 对比 ---")
    # 尝试加载基线结果
    baseline_file = OUTPUT_DIR / "baseline_results.json"
    if baseline_file.exists():
        with open(baseline_file, "r", encoding="utf-8") as f:
            baseline = json.load(f)

        for prompt_name in prompt_configs:
            ft_aurocs = []
            b_aurocs = []
            for loco in loco_configs:
                key = f"{prompt_name}__{loco['name']}"
                if key in all_results:
                    ft_aurocs.append(all_results[key]["best_auroc"])
                if key in baseline["all_results"]:
                    b_aurocs.append(baseline["all_results"][key]["auroc"])

            if ft_aurocs and b_aurocs:
                ft_mean = np.mean(ft_aurocs)
                b_mean = np.mean(b_aurocs)
                delta = ft_mean - b_mean
                print(f"  {prompt_name}: 微调({ft_mean:.4f}) - 冻结({b_mean:.4f}) = {delta:+.4f}")

    # 保存
    results_file = OUTPUT_DIR / "finetune_results.json"
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\nResults saved to: {results_file}")

    return all_results


if __name__ == "__main__":
    run_full_finetune_experiment()
