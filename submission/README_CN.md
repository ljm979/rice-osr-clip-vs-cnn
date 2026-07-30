# 水稻叶片病害开集识别 — 多范式评估框架

## 论文信息

- **标题**: Open-Set Recognition of Rice Leaf Diseases: An Evaluation Framework Spanning Vision-Language, Convolutional, Self-Supervised, and Classical Paradigms
- **作者**: Jiaming Li (李佳名), ORCID: 0009-0004-0189-2925
- **单位**: Xinjiang University of Political Science and Law
- **目标期刊**: Computers and Electronics in Agriculture (IF 10.3)
- **状态**: 投稿准备中

## 文件说明

```
rice-osr-submission/
├── manuscript.pdf               # 编译后 PDF (68 页)
├── manuscript.tex               # LaTeX 源文件 (elsarticle 模板)
├── references.bib               # BibTeX 参考文献 (34 条)
├── submission/
│   ├── cover_letter.txt         # 投稿 Cover Letter
│   └── highlights.txt           # 5 条 Highlights (≤85 字符)
├── experiment/
│   ├── figures/                 # 全部 12 张图 (PNG 300 dpi)
│   │   ├── fig0_framework.png           # 评估框架
│   │   ├── fig1_auroc_comparison.png    # 4 方法 AUROC 对比
│   │   ├── fig2_radar_cnn_vs_clip.png   # 5 指标雷达图
│   │   ├── fig3_per_epoch_trajectories.png  # 训练轨迹
│   │   ├── fig4_difficulty_heatmap.png  # 难度热力图
│   │   ├── fig5_grand_mean_ranking.png  # Grand Mean 排名
│   │   ├── fig_cross_dataset_grand_mean.png  # 跨数据集对比
│   │   ├── fig_gradcam_panel.png        # Grad-CAM 注意力面板
│   │   ├── fig_umap_comparison.png      # UMAP 4 方法对比
│   │   ├── fig_umap_cross_dataset.png   # 跨数据集特征偏移
│   │   └── fig_umap_svm_color.png       # SVM 颜色混杂消融
│   │   └── graphical_abstract.png       # 图形摘要
│   ├── output/                  # 实验原始数据 (JSON)
│   │   ├── cross_dataset_comparison.json    # 跨数据集全量对比
│   │   ├── baseline_svm.json              # SVM 基线结果
│   │   ├── baseline_dinov2.json           # DINOv2 基线结果
│   │   ├── significance_5metric_repeats.json  # CNN/CLIP 5 种子重复
│   │   ├── near_distance_results.json     # 近距离开集结果
│   │   ├── far_distance_results.json      # 远距离开集结果
│   │   ├── svm_ablation.json              # SVM 颜色消融结果
│   │   └── gradcam_results.json           # Grad-CAM 结果索引
│   ├── gradcam_cnn.py           # Grad-CAM 生成脚本
│   ├── umap_visualize.py        # UMAP 可视化脚本
│   ├── umap_enhanced.py         # UMAP 增强 (跨数据集 + 颜色消融)
│   ├── baseline_svm.py          # SVM 基线实验
│   ├── baseline_dinov2.py       # DINOv2 基线实验
│   ├── svm_color_ablation.py    # SVM 颜色消融实验
│   ├── config.py                # 实验配置
│   └── osr_metrics.py           # OSR 评估指标
```

## 数据集

本实验使用以下公开数据集：
1. **Mendeley Rice Leaf Disease Image Samples** (Sethy et al., 2020, doi:10.17632/fwcj7stb8r.1)
2. **Baidu AI Studio** 四分类水稻叶片病害数据集
3. **Kaggle Rice Leaf Disease Dataset (10 classes)** (Shivas86, 2024, kaggle.com/datasets/shivas86/rice-leaf-disease-dataset)

合并后共 10,030 张 RGB 图像，6 个病害类别 + 健康对照。

## 代码仓库

GitHub: https://github.com/ljm979/rice-osr-clip-vs-cnn

## 编译方式

```bash
pdflatex manuscript.tex
bibtex manuscript
pdflatex manuscript.tex
pdflatex manuscript.tex
```

## 联系方式

Email: 2524034755@xjzfu.edu.cn
