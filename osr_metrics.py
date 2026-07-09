# -*- coding: utf-8 -*-
"""OSR 评估指标：AUROC, OSCR, FPR@TPR95, AUPR"""

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score


def compute_osr_metrics(scores_known, scores_unknown):
    """
    计算 OSR 全套指标。

    Parameters
    ----------
    scores_known : np.ndarray, shape (N_known,)
        已知类测试样本的 OSR score（如 MSP 最大值）。
    scores_unknown : np.ndarray, shape (N_unknown,)
        未知类测试样本的 OSR score。

    Returns
    -------
    dict with keys: auroc, osrc_at_05, osrc_at_10, fpr_at_tpr95, aupr
    """
    # --- 构建二分类标签: 未知类=1 (正类), 已知类=0 (负类) ---
    # AUROC 和 AUPR 使用 score 作为判别值（score 越低 → 越可能是未知类）
    y_true = np.concatenate([
        np.zeros(len(scores_known)),    # 已知类 → label 0
        np.ones(len(scores_unknown)),   # 未知类 → label 1
    ])
    y_score = np.concatenate([
        -scores_known,     # 取负：低 MSP → 高异常分
        -scores_unknown,
    ])

    # AUROC
    auroc = roc_auc_score(y_true, y_score)

    # AUPR
    aupr = average_precision_score(y_true, y_score)

    # --- FPR@TPR95 ---
    # 在 OSR 中: TPR = 已知类正确接受率, FPR = 未知类误接受率
    # 设置阈值使 TPR=0.95（即 95% 已知类被正确分类），计算此时的 FPR
    known_correct = scores_known  # MSP，越大越确定是已知类
    unknown_accepted = scores_unknown

    # 扫描所有阈值
    thresholds = np.sort(np.concatenate([known_correct, unknown_accepted]))
    tpr_list = []
    fpr_list = []
    for thresh in thresholds:
        tpr = np.mean(known_correct >= thresh)      # 已知类被接受的比例
        fpr = np.mean(unknown_accepted >= thresh)   # 未知类被接受的比例
        tpr_list.append(tpr)
        fpr_list.append(fpr)

    tpr_arr = np.array(tpr_list)
    fpr_arr = np.array(fpr_list)

    # 找到 TPR 最接近 0.95 的点
    idx = np.argmin(np.abs(tpr_arr - 0.95))
    fpr_tpr95 = fpr_arr[idx]

    # --- OSCR (Open-Set Classification Rate) ---
    # OSCR: 在不同拒识率下的正确分类率
    fpr_oscr, tpr_oscr, _ = roc_curve(y_true, y_score)
    # OSCR 用不同的 FPR 阈值下的 TPR 作为曲线
    # 报告 FPR=0.05 和 0.10 时的值
    osrc_05 = _interpolate_tpr_at_fpr(tpr_oscr, fpr_oscr, target_fpr=0.05)
    osrc_10 = _interpolate_tpr_at_fpr(tpr_oscr, fpr_oscr, target_fpr=0.10)

    return {
        "auroc": auroc,
        "aupr": aupr,
        "fpr_at_tpr95": fpr_tpr95,
        "osrc_at_05": osrc_05,
        "osrc_at_10": osrc_10,
    }


def _interpolate_tpr_at_fpr(tpr, fpr, target_fpr):
    """从 ROC 曲线中插值获取指定 FPR 处的 TPR"""
    # 找到最接近 target_fpr 的索引
    idx = np.argmin(np.abs(fpr - target_fpr))
    return tpr[idx]


def evaluate_all_loco(results_dict):
    """汇总所有 LOCO 配置的评估结果"""
    summary = {}
    for cfg_name, metrics in results_dict.items():
        for metric_name, value in metrics.items():
            key = f"{cfg_name}__{metric_name}"
            summary[key] = value

    # 汇总均值
    all_aurocs = [m["auroc"] for m in results_dict.values()]
    summary["MEAN_auroc"] = np.mean(all_aurocs)
    summary["STD_auroc"] = np.std(all_aurocs)

    return summary


def print_metrics(metrics, prefix=""):
    """格式化打印 OSR 指标"""
    print(f"{prefix}AUROC:      {metrics['auroc']:.4f}")
    print(f"{prefix}AUPR:       {metrics['aupr']:.4f}")
    print(f"{prefix}FPR@TPR95:  {metrics['fpr_at_tpr95']:.4f}")
    print(f"{prefix}OSCR@FPR05: {metrics['osrc_at_05']:.4f}")
    print(f"{prefix}OSCR@FPR10: {metrics['osrc_at_10']:.4f}")
