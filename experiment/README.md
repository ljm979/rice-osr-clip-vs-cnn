# CLIP 水稻叶部病害 OSR 实验 —— 快速启动指南

## 文件结构

```
experiment/
├── config.py                 # 全局配置（路径、类别、提示、超参数）
├── data_prepare.py           # Phase 1: 数据预处理
├── osr_metrics.py            # OSR 评估指标（AUROC, OSCR, FPR@TPR95, AUPR）
├── experiment_baseline.py    # Phase 3: 冻结 CLIP 基线实验 (2×3 因子)
├── experiment_finetune.py    # Phase 4: 微调 CLIP 实验 (2×3 因子)
├── experiment_semantic.py    # Phase 5: 语义距离梯度实验
├── run_all.py                # 主入口
└── output/                   # 实验结果（自动创建）
    ├── baseline_results.json
    ├── finetune_results.json
    └── semantic_gradient_results.json
```

## 快速开始

### Step 0: 安装依赖

```bash
cd "C:\Users\lenovo\Desktop\水稻数据集\文章"
python install_deps.py
```

### Step 1: 数据预处理

```bash
cd experiment
python data_prepare.py
```

### Step 2: 运行基线实验（冻结 CLIP）

```bash
python run_all.py --phase 3
```

### Step 3: 运行微调实验

```bash
python run_all.py --phase 4
```

### Step 4: 语义距离梯度实验

```bash
python run_all.py --phase 5
```

### 一键运行全部

```bash
python run_all.py
```

## 实验矩阵

```
         │  G₁ (粗粒度)   │  G₂ (中粒度)   │  G₃ (细粒度)
  ───────┼───────────────┼───────────────┼──────────────
  F₀ 冻结 │  Cell 1       │  Cell 2       │  Cell 3
  ───────┼───────────────┼───────────────┼──────────────
  F₁ 微调 │  Cell 4       │  Cell 5       │  Cell 6
```

每个 Cell 内：6 个 LOCO 配置 × 5 次重复 = 30 次评估

总计：6 cells × 30 = 180 次评估

## 关键配置说明

- `KNOWN_CLASSES`: Brown_Spot, Leaf_Blast, Neck_Blast, Bacterial_Blight, Tungro, Healthy
- `PROMPTS_G1/G2/G3`: 中英混合三级粒度文本提示
- `RANDOM_SEED = 42`: 固定种子确保可复现
- `FINETUNE_EPOCHS = 5`: 微调 epoch 数（CPU 友好）

## 评估指标

| 指标 | 含义 |
|:---|:---|
| AUROC | 未知类拒绝的整体能力 (越高越好) |
| AUPR | 类不平衡下的精度-召回 (越高越好) |
| FPR@TPR95 | 确保 95% 已知类正确时的未知类误受率 (越低越好) |
| OSCR@FPR05 | FPR=5% 时的正确分类率 (越高越好) |
