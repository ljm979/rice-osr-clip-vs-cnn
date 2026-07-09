# -*- coding: utf-8 -*-
"""全局配置文件 —— CLIP 水稻叶部病害 OSR 实验"""

import pathlib

# ── 路径 ─────────────────────────────────────────────────────────────
BASE_DIR = pathlib.Path(r"D:\水稻数据集")
DATA_DIR = BASE_DIR / "图片"      # ← 实际图片在这里
OUTPUT_DIR = pathlib.Path(r"D:\水稻数据集\文章\experiment\output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── 数据集 ───────────────────────────────────────────────────────────
KAGGLE_DIR = DATA_DIR / "01_Rice_4class_Kaggle" / "Rice"
MENDELEY_DIR = DATA_DIR / "02_Mendeley_RiceLeaf"

# ── 类别映射 ─────────────────────────────────────────────────────────
# 合并两个数据集的同类病害（拼写差异）
CLASS_MERGE_MAP = {
    "Brown_Spot":   "Brown_Spot",       # Kaggle 命名
    "Brownspot":    "Brown_Spot",       # Mendeley 命名 → 合并到 Brown_Spot
    "Leaf_Blast":   "Leaf_Blast",
    "Blast":        "Leaf_Blast",       # Mendeley "Blast" 即叶瘟 → 合并
    "Neck_Blast":   "Neck_Blast",
    "Bacterialblight": "Bacterial_Blight",
    "Bacterialblight": "Bacterial_Blight",
    "Tungro":       "Tungro",
    "Healthy":      "Healthy",
}

# 最终已知类列表 (K=6)
KNOWN_CLASSES = [
    "Brown_Spot",       # 胡麻叶斑病
    "Leaf_Blast",       # 叶瘟
    "Neck_Blast",       # 穗颈瘟
    "Bacterial_Blight", # 白叶枯病
    "Tungro",           # 东格鲁病毒病
    "Healthy",          # 健康叶片
]

# 类别中文名
CLASS_CN = {
    "Brown_Spot":       "胡麻叶斑病",
    "Leaf_Blast":       "稻瘟病（叶瘟）",
    "Neck_Blast":       "稻瘟病（穗颈瘟）",
    "Bacterial_Blight": "白叶枯病",
    "Tungro":           "东格鲁病毒病",
    "Healthy":          "健康叶片",
}

# ── 提示粒度定义 ─────────────────────────────────────────────────────
# G₁: 粗粒度 — 类别名
# G₂: 中粒度 — 类别名 + 水稻叶部病害
# G₃: 细粒度 — 类别名 + 病原类型 + 视觉症状描述

PROMPTS_G1 = {
    "Brown_Spot":       "Brown Spot on rice leaf",
    "Leaf_Blast":       "Leaf Blast on rice leaf",
    "Neck_Blast":       "Neck Blast on rice",
    "Bacterial_Blight": "Bacterial Blight on rice leaf",
    "Tungro":           "Tungro disease on rice",
    "Healthy":          "Healthy rice leaf",
}

PROMPTS_G2 = {
    "Brown_Spot":       "Brown Spot, a common fungal rice leaf disease",
    "Leaf_Blast":       "Leaf Blast, a common fungal rice leaf disease",
    "Neck_Blast":       "Neck Blast, a fungal rice disease affecting the panicle",
    "Bacterial_Blight": "Bacterial Blight, a common bacterial rice leaf disease",
    "Tungro":           "Tungro, a common viral rice disease",
    "Healthy":          "Healthy rice leaf, normal green leaf without disease",
}

PROMPTS_G3 = {
    "Brown_Spot":       (
        "Brown Spot (胡麻叶斑病), a fungal rice leaf disease caused by Bipolaris oryzae, "
        "characterized by small circular to oval brown lesions with gray or whitish centers "
        "and dark brown margins, typically appearing on older leaves"
    ),
    "Leaf_Blast":       (
        "Leaf Blast (稻瘟病叶瘟), a fungal rice disease caused by Magnaporthe oryzae, "
        "characterized by spindle-shaped or elliptical lesions with brown to reddish-brown margins, "
        "gray or whitish necrotic centers, lesions expanding and coalescing under wet conditions"
    ),
    "Neck_Blast":       (
        "Neck Blast (稻瘟病穗颈瘟), a fungal rice disease caused by Magnaporthe oryzae, "
        "characterized by dark brown to black necrotic lesions on the neck node of the rice panicle, "
        "causing the entire panicle to turn white and sterile above the infection point"
    ),
    "Bacterial_Blight": (
        "Bacterial Blight (白叶枯病), a bacterial rice disease caused by Xanthomonas oryzae pv. oryzae, "
        "characterized by water-soaked lesions along leaf margins that turn yellow to white, "
        "wavy lesion edges, lesions extending from leaf tip downward under wet conditions"
    ),
    "Tungro":           (
        "Tungro (东格鲁病毒病), a viral rice disease transmitted by green leafhoppers (Nephotettix spp.), "
        "characterized by yellow-orange to orange-yellow discoloration of leaves starting from leaf tips, "
        "stunted plant growth, reduced tillering, and partially filled grains"
    ),
    "Healthy":          (
        "Healthy rice leaf (健康水稻叶片), uniformly green leaf blade without any lesions, "
        "spots, discoloration, or deformity, smooth leaf surface with parallel venation, "
        "normal turgor and typical elongated lanceolate shape"
    ),
}

# ── 实验参数 ─────────────────────────────────────────────────────────
RANDOM_SEED = 42
NUM_REPEATS = 5           # 每条件重复 5 次
TEST_RATIO = 0.20         # 测试集比例
VAL_RATIO = 0.10          # 验证集比例 (从训练集中划分)

# 微调参数
FINETUNE_EPOCHS = 5
FINETUNE_LR = 1e-5
FINETUNE_BATCH_SIZE = 32
FINETUNE_LAYERS = 3       # 解冻最后 3 层

# CLIP 参数
CLIP_MODEL = "ViT-B/32"
IMAGE_SIZE = 224

# OSR 评估参数
OSR_SCORE = "msp"         # 默认: maximum softmax probability

# ── CNN OSR 实验参数 ───────────────────────────────────────────────────
CNN_BACKBONES = ["ResNet50", "EfficientNetB0"]
CNN_OSR_METHODS = ["SoftMax_MSP", "Feature_Prototype"]
CNN_EPOCHS = 5
CNN_LR = 1e-5
CNN_BATCH_SIZE = 8   # minimal for RTX 5060 8GB debug
CNN_NUM_REPEATS = 3
