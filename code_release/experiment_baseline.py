# -*- coding: utf-8 -*-
"""
Phase 3: 冻结 CLIP 基线实验
──────────────────────────────
实验设计: 2 (F: frozen only) × 3 (G: G₁/G₂/G₃)
因变量: OSR AUROC (及其他 OSR 指标)

先以 leave-one-class-out (LOCO) 方式快速验证实验管线:
  - 每个 LOCO 配置: 1 个类别作为"伪未知类"，其余 5 个作为已知类
  - 6 个 LOCO × 3 个 G × 5 次重复 = 90 次独立评估
"""

import json
import time
import numpy as np
import torch
from clip_adapter import load as clip_load, tokenize as clip_tokenize
from PIL import Image
from pathlib import Path
from tqdm import tqdm

from config import *
from osr_metrics import compute_osr_metrics, print_metrics


# ── 1. 加载 CLIP 模型 ────────────────────────────────────────────────
def load_clip():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"加载 CLIP {CLIP_MODEL} on {device}...")
    model, preprocess = clip_load(CLIP_MODEL, device=device)
    model.eval()
    return model, preprocess, device


# ── 2. 编码文本提示 ──────────────────────────────────────────────────
@torch.no_grad()
def encode_text_prompts(model, prompt_dict, class_names, device):
    """为每个类别编码文本提示 → text_features [K, D]"""
    prompts = [prompt_dict[c] for c in class_names]
    text_tokens = clip_tokenize(prompts).to(device)
    text_features = model.encode_text(text_tokens)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    return text_features


# ── 3. 编码图像 ──────────────────────────────────────────────────────
@torch.no_grad()
def encode_images(model, preprocess, image_paths, device, batch_size=64):
    """批量编码图像 → image_features [N, D]"""
    all_features = []
    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i:i + batch_size]
        images = []
        valid_indices = []
        for j, p in enumerate(batch_paths):
            try:
                img = preprocess(Image.open(p).convert("RGB"))
                images.append(img)
                valid_indices.append(j)
            except Exception as e:
                print(f"  [WARN] Corrupt image skipped: {p} ({e})")
        if not images:
            continue
        image_batch = torch.stack(images).to(device)
        features = model.encode_image(image_batch)
        features = features / features.norm(dim=-1, keepdim=True)
        all_features.append(features.cpu())
    if not all_features:
        return None
    return torch.cat(all_features, dim=0)


# ── 4. OSR 推理 ──────────────────────────────────────────────────────
@torch.no_grad()
def osr_inference(image_features, text_features):
    """
    计算 OSR score = logit 中最大 softmax 概率 (MSP)

    Returns
    -------
    scores : np.ndarray [N]  — 每个样本的 MSP（或等效 score）
    predictions : np.ndarray [N] — 分类结果
    """
    # cosine similarity → logits
    logits = image_features @ text_features.T  # [N, K]
    # CLIP 使用 logit_scale
    probs = logits.softmax(dim=-1)  # [N, K]
    scores = probs.max(dim=-1).values.cpu().numpy()  # MSP
    predictions = probs.argmax(dim=-1).cpu().numpy()
    return scores, predictions


# ── 5. 单次 LOCO 运行 ────────────────────────────────────────────────
@torch.no_grad()
def run_one_loco(model, preprocess, device, known_classes, unknown_class,
                 prompt_dict, data_root, seed=None):
    """
    对一个 LOCO 配置做一次完整的 OSR 评估。

    Parameters
    ----------
    known_classes : list — 已知类类别名
    unknown_class : str — 作为未知类的类别名
    prompt_dict : dict — 文本提示字典
    data_root : Path — 统一数据目录根

    Returns
    -------
    dict — OSR 指标
    """
    if seed is not None:
        np.random.seed(seed)

    # --- 编码文本 ---
    text_features = encode_text_prompts(model, prompt_dict, known_classes, device)

    # --- 编码已知类测试图像 ---
    known_images = []
    for cls in known_classes:
        cls_dir = data_root / "test" / cls
        if cls_dir.exists():
            known_images.extend([str(p) for p in cls_dir.glob("*.[jpJP][pnPN]*")])
    known_features = encode_images(model, preprocess, known_images, device)

    # --- 编码未知类测试图像 ---
    unknown_dir = data_root / "test" / unknown_class
    unknown_images = [str(p) for p in unknown_dir.glob("*.[jpJP][pnPN]*")] if unknown_dir.exists() else []
    unknown_features = encode_images(model, preprocess, unknown_images, device)

    if known_features is None or unknown_features is None:
        return {"auroc": float("nan"), "aupr": float("nan"),
                "fpr_at_tpr95": float("nan"),
                "osrc_at_05": float("nan"), "osrc_at_10": float("nan")}

    known_features = known_features.to(device)
    unknown_features = unknown_features.to(device)

    # --- 计算 scores ---
    scores_known, _ = osr_inference(known_features, text_features)
    scores_unknown, _ = osr_inference(unknown_features, text_features)

    # --- 计算指标 ---
    metrics = compute_osr_metrics(scores_known, scores_unknown)

    return metrics


# ── 6. 运行完整 2×3 因子实验 (Frozen 基线) ─────────────────────────────
def run_full_baseline():
    """Frozen CLIP × 3 提示粒度 × 6 LOCO × 5 重复"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"加载 CLIP {CLIP_MODEL} on {device}...")
    model, preprocess = clip_load(CLIP_MODEL, device=device)
    model.eval()

    data_root = DATA_DIR / "organized"

    # 检查数据是否存在
    if not data_root.exists():
        print(f"[ERROR] Data dir not found: {data_root}")
        print("   请先运行 data_prepare.py")
        return

    prompt_configs = {
        "G1_coarse": PROMPTS_G1,
        "G2_medium": PROMPTS_G2,
        "G3_fine": PROMPTS_G3,
    }

    # 所有 LOCO 配置
    loco_configs = []
    for held_out in KNOWN_CLASSES:
        known = [c for c in KNOWN_CLASSES if c != held_out]
        # 检查 test 目录是否存在
        test_dir = data_root / "test" / held_out
        if test_dir.exists() and list(test_dir.glob("*.[jpJP][pnPN]*")):
            loco_configs.append({
                "name": f"LOCO_{held_out}",
                "known": known,
                "unknown": held_out,
            })
        else:
            print(f"  [WARN] Skipping {held_out}: test dir empty or missing")

    print(f"\n实验矩阵: {len(prompt_configs)} 提示 × {len(loco_configs)} LOCO × {NUM_REPEATS} 重复")
    print(f"总计 {len(prompt_configs) * len(loco_configs) * NUM_REPEATS} 次评估\n")

    all_results = {}
    start_time = time.time()

    for prompt_name, prompt_dict in prompt_configs.items():
        print(f"\n{'='*50}")
        print(f"提示: {prompt_name}")
        print(f"{'='*50}")

        for loco_idx, loco in enumerate(loco_configs):
            print(f"\n  [{loco_idx+1}/{len(loco_configs)}] {loco['name']}")
            print(f"    已知类 ({len(loco['known'])}): {loco['known']}")
            print(f"    未知类: {loco['unknown']}")

            repeat_metrics = []
            for rep in range(NUM_REPEATS):
                seed = RANDOM_SEED + rep * 100 + loco_idx
                metrics = run_one_loco(
                    model, preprocess, device,
                    loco["known"], loco["unknown"],
                    prompt_dict, data_root, seed=seed
                )
                if not np.isnan(metrics["auroc"]):
                    repeat_metrics.append(metrics)

            if repeat_metrics:
                # 汇总重复结果
                avg_metrics = {}
                for key in repeat_metrics[0].keys():
                    vals = [m[key] for m in repeat_metrics]
                    avg_metrics[key] = np.mean(vals)
                    avg_metrics[f"{key}_std"] = np.std(vals)

                all_results[f"{prompt_name}__{loco['name']}"] = avg_metrics
                print(f"    AUROC: {avg_metrics['auroc']:.4f} ± {avg_metrics['auroc_std']:.4f}")
            else:
                print(f"    [ERROR] All repeats failed")
                all_results[f"{prompt_name}__{loco['name']}"] = {"auroc": float("nan")}

    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"Baseline experiment done, elapsed {elapsed:.0f}s")
    print(f"{'='*60}")

    # --- 汇总 ---
    print("\n--- 按提示粒度汇总 (所有 LOCO 平均) ---")
    summary = {}
    for prompt_name in prompt_configs:
        aurocs = []
        for loco in loco_configs:
            key = f"{prompt_name}__{loco['name']}"
            if key in all_results and not np.isnan(all_results[key].get("auroc", float("nan"))):
                aurocs.append(all_results[key]["auroc"])
        if aurocs:
            mean_auroc = np.mean(aurocs)
            std_auroc = np.std(aurocs)
            summary[prompt_name] = {"mean_auroc": mean_auroc, "std_auroc": std_auroc, "n": len(aurocs)}
            print(f"  {prompt_name}: AUROC = {mean_auroc:.4f} ± {std_auroc:.4f} (n={len(aurocs)})")

    # --- 保存结果 ---
    results_file = OUTPUT_DIR / "baseline_results.json"
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump({
            "all_results": {k: {kk: float(vv) if isinstance(vv, (np.floating, np.integer)) else vv
                                 for kk, vv in v.items()}
                             for k, v in all_results.items()},
            "summary": {k: {kk: float(vv) for kk, vv in v.items()}
                         for k, v in summary.items()},
            "config": {
                "model": CLIP_MODEL,
                "known_classes": KNOWN_CLASSES,
                "num_repeats": NUM_REPEATS,
                "loco_configs": [l["name"] for l in loco_configs],
            }
        }, f, ensure_ascii=False, indent=2)
    print(f"\nResults saved to: {results_file}")

    return all_results, summary


# ── main ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    run_full_baseline()
