# P0-P2 实验结果总览

## 文件清单

### Figures（论文可直接使用）
| 文件 | 大小 | 说明 |
|------|------|------|
| `figures/fig_cross_dataset_grand_mean.png` | 126K | 跨数据集 Grand Mean 对比柱状图 |
| `figures/fig_cross_dataset_per_class.png` | 363K | 4方法×6类别 原始 vs Kaggle 分组对比 |
| `figures/fig_generalization_gap.png` | 110K | 泛化差距图（越高=越过拟合） |
| `figures/fig_umap_comparison.png` | 241K | 4方法 UMAP 特征空间 2×2 面板 |
| `output/gradcam/gradcam_*.png` | 13M | 6张 Grad-CAM 热力图（每LOCO一张） |

### Data（可引用数值）
| 文件 | 大小 | 说明 |
|------|------|------|
| `output/validation_kaggle_extra.json` | 35K | 跨数据集完整结果（48 task 原始数据+summary） |
| `output/cross_dataset_comparison.json` | 6.9K | 原始 vs Kaggle 对比（含泛化差距） |
| `output/gradcam_results.json` | 1.4K | Grad-CAM 生成记录 |

### Checkpoints（可用于后续分析）
| 文件 | 大小 |
|------|------|
| `output/cnn_checkpoints/cnn_*_seed42.pth` | 6×91M = 541M |

---

## P0: 跨数据集验证

### Grand Mean AUROC 对比

| 方法 | 原始实验 | Kaggle-extra | 泛化差距 |
|------|---------|-------------|----------|
| **DINOv2 (Frozen)** | 0.7782 | **0.8236** | **+0.045** ↑ |
| SVM (Handcrafted) | 0.8060 | 0.7515 | -0.055 |
| CNN (R50+Proto) | 0.9001 | 0.7419 | -0.158 |
| CLIP (G2 Frozen) | 0.8735 | 0.5827 | -0.291 |

### 关键结论
1. **DINOv2 泛化最强**：跨数据集甚至优于同域（+0.045），foundation model 天然优势
2. **CLIP 跨域崩盘**：从 0.8735 跌至 0.5827（-0.291），对原数据集严重过拟合
3. **SVM 最稳定**：仅下降 0.055，手工特征跨数据集鲁棒性好
4. **CNN 中等退化**：下降 0.158，仍需正则化改进

---

## P1: Grad-CAM 可视化

6 个 LOCO 任务各训练 ResNet-50 (5 epochs)，保存最佳 checkpoint 并生成 Grad-CAM。

| LOCO (Unknown) | Best Epoch | AUROC |
|----------------|-----------|-------|
| Bacterial_Blight | E5 | 0.7631 |
| Brown_Spot | E5 | 0.6438 |
| Leaf_Blast | E4 | 0.6909 |
| Neck_Blast | E3 | 0.7598 |
| Tungro | E5 | 0.8883 |
| Healthy | E5 | 0.7879 |

每张 Grad-CAM 图包含：Correct / Wrong / Unknown 三列热力图叠加。

---

## P2: UMAP 特征空间

4 种方法在同一测试集上的 2D UMAP 投影，黑色 X 标记为未知类样本。

| 方法 | 样本数 | 原始维度 |
|------|--------|----------|
| CNN (ResNet-50) | 600 | 2048 |
| CLIP (ViT-B/32) | 600 | 512 |
| SVM (Handcrafted) | 200 | 86 |
| DINOv2 (ViT-B/14) | 200 | 768 |

---

## P3 (待做): 远距离未知类测试

计划使用 IP102（昆虫）或 PlantVillage（其他作物病害）作为 far-distance unknown，测试 4 种方法的 OSR 极限。

---

## 论文材料就绪状态

| 材料 | 状态 | 位置 |
|------|------|------|
| 框架图 | ✅ | `figures/fig0_framework.png` |
| AUROC 对比柱状图 | ✅ | `figures/fig1_auroc_comparison.png` |
| CNN vs CLIP 雷达图 | ✅ | `figures/fig2_radar_cnn_vs_clip.png` |
| Per-epoch 轨迹 | ✅ | `figures/fig3_per_epoch_trajectories.png` |
| 难度热力图 | ✅ | `figures/fig4_difficulty_heatmap.png` |
| Grand Mean 排名 | ✅ | `figures/fig5_grand_mean_ranking.png` |
| ROC 曲线 | ✅ | `figures/fig1_roc_curves.png` |
| FPR 对比 | ✅ | `figures/fig3_fpr_comparison.png` |
| **跨数据集 Grand Mean** | ✅ **NEW** | `figures/fig_cross_dataset_grand_mean.png` |
| **跨数据集 Per-Class** | ✅ **NEW** | `figures/fig_cross_dataset_per_class.png` |
| **泛化差距图** | ✅ **NEW** | `figures/fig_generalization_gap.png` |
| **Grad-CAM** | ✅ **NEW** | `output/gradcam/gradcam_*.png` |
| **UMAP 特征空间** | ✅ **NEW** | `figures/fig_umap_comparison.png` |
| 远距离未知类测试 | ⏳ P3 | - |
