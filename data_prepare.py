# -*- coding: utf-8 -*-
"""数据预处理：合并两个数据集，统一类别标签，生成 train/val/test 划分"""

import pathlib
import random
import shutil
from collections import defaultdict
from PIL import Image
import numpy as np

from config import *

# ── 1. 扫描所有图像并映射到统一类别 ──────────────────────────────────
def scan_images():
    """扫描所有数据集，返回 {unified_class_name: [image_path, ...]}"""
    class_images = defaultdict(list)
    errors = []

    # 01_Rice_4class_Kaggle — 有 train/test 子目录
    for split in ["train", "test"]:
        split_dir = KAGGLE_DIR / split
        if not split_dir.exists():
            continue
        for cls_dir in sorted(split_dir.iterdir()):
            if not cls_dir.is_dir():
                continue
            # cls_dir.name 格式: "Rice___Brown_Spot"
            raw_name = cls_dir.name.replace("Rice___", "")
            unified = CLASS_MERGE_MAP.get(raw_name, raw_name)
            imgs = list(cls_dir.glob("*.[jJ][pP]*[gG]")) + \
                   list(cls_dir.glob("*.[pP][nN][gG]")) + \
                   list(cls_dir.glob("*.[jJ][pP][eE]*[gG]"))
            for img in imgs:
                if img.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                    class_images[unified].append(str(img))

    # 02_Mendeley_RiceLeaf — 无 split，全在一个目录
    for cls_dir in sorted(MENDELEY_DIR.iterdir()):
        if not cls_dir.is_dir():
            continue
        raw_name = cls_dir.name
        unified = CLASS_MERGE_MAP.get(raw_name, raw_name)
        imgs = list(cls_dir.glob("*.[jJ][pP]*[gG]")) + \
               list(cls_dir.glob("*.[pP][nN][gG]")) + \
               list(cls_dir.glob("*.[jJ][pP][eE]*[gG]"))
        for img in imgs:
            if img.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                class_images[unified].append(str(img))

    # 报告
    print("=== 数据集扫描结果 ===")
    for cls in sorted(class_images.keys()):
        print(f"  {cls}: {len(class_images[cls])} 张")
    print(f"  总计: {sum(len(v) for v in class_images.values())} 张")

    # 检查哪些已知类没有数据
    missing = [c for c in KNOWN_CLASSES if c not in class_images]
    if missing:
        print(f"\n⚠️  缺失类别: {missing}")

    return class_images

# ── 2. 验证图像完整性 ────────────────────────────────────────────────
def validate_images(class_images):
    """删除损坏的图像"""
    removed = []
    for cls, paths in class_images.items():
        valid = []
        for p in paths:
            try:
                with Image.open(p) as img:
                    img.verify()
                valid.append(p)
            except Exception:
                removed.append(p)
        class_images[cls] = valid
    if removed:
        print(f"\n⚠️  移除 {len(removed)} 张损坏图像")
    return class_images

# ── 3. 划分训练/验证/测试集 ──────────────────────────────────────────
def split_data(class_images, seed=RANDOM_SEED):
    """对每个已知类别分层抽样划分 train/val/test"""
    random.seed(seed)
    splits = {"train": defaultdict(list), "val": defaultdict(list), "test": defaultdict(list)}

    for cls in KNOWN_CLASSES:
        paths = class_images.get(cls, [])
        if not paths:
            print(f"  ⚠️  {cls}: 无数据，跳过")
            continue
        random.shuffle(paths)
        n = len(paths)
        n_test = max(1, int(n * TEST_RATIO))
        n_val = max(1, int(n * VAL_RATIO))
        n_train = n - n_test - n_val

        splits["test"][cls] = paths[:n_test]
        splits["val"][cls] = paths[n_test:n_test + n_val]
        splits["train"][cls] = paths[n_test + n_val:]

        print(f"  {cls}: train={len(splits['train'][cls])}, "
              f"val={len(splits['val'][cls])}, test={len(splits['test'][cls])}")

    return splits

# ── 4. 复制到统一目录结构 ────────────────────────────────────────────
def organize_files(splits, output_root):
    """将划分后的文件复制到统一目录"""
    for split_name, split_data in splits.items():
        for cls, paths in split_data.items():
            dst_dir = output_root / split_name / cls
            dst_dir.mkdir(parents=True, exist_ok=True)
            for src in paths:
                dst = dst_dir / pathlib.Path(src).name
                if not dst.exists():
                    shutil.copy2(src, dst)
    print(f"\n✅ 数据已组织到: {output_root}")

# ── 5. 生成 leave-one-class-out 未知类配置 ───────────────────────────
def make_loco_config(class_images):
    """返回每种 leave-one-class-out 的（已知类列表, 未知类）"""
    configs = []
    for held_out in KNOWN_CLASSES:
        known = [c for c in KNOWN_CLASSES if c != held_out]
        configs.append({
            "name": f"LOCO-{held_out}",
            "known_classes": known,
            "unknown_class": held_out,
            "semantic_distance": 0,  # 同属（都是水稻病害）
        })
    return configs

# ── main ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("Phase 1: 数据预处理")
    print("=" * 60)

    class_images = scan_images()
    class_images = validate_images(class_images)

    # 检查已知类覆盖
    available = [c for c in KNOWN_CLASSES if class_images.get(c)]
    print(f"\n可用已知类: {len(available)}/{len(KNOWN_CLASSES)}")
    print(f"  {available}")

    # 划分
    print("\n--- 数据划分 ---")
    splits = split_data(class_images)

    # 组织到统一目录
    organized_dir = DATA_DIR / "organized"
    organize_files(splits, organized_dir)

    # LOCO 配置
    print("\n--- Leave-One-Class-Out 配置 ---")
    loco_configs = make_loco_config(class_images)
    for cfg in loco_configs:
        print(f"  {cfg['name']}: 已知={cfg['known_classes']}, 未知={cfg['unknown_class']}")

    print("\n✅ 数据预处理完成")
