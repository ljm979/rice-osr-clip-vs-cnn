# -*- coding: utf-8 -*-
"""
Phase 5: 语义距离梯度实验
──────────────────────────────
目标: 检验 OSR AUROC 沿 WordNet 语义距离梯度的衰减形式，
      判断是连续衰减还是存在相变断点。

未知类按语义距离分层:
  d=0: 同属 — 水稻的其他病害（LOCO 伪未知类）
  d=1: 同科 — 其他 Poaceae 科作物病害（小麦、玉米）
  d=2: 同目 — 其他 Poales 目植物病害（香蕉叶斑病等）
  d=3: 跨目 — 茄科等远缘作物病害（番茄早疫病等）
"""

import json
import numpy as np
import torch
from clip_adapter import load as clip_load, tokenize as clip_tokenize
from pathlib import Path
from scipy import stats
from sklearn.linear_model import LinearRegression

from config import *
from osr_metrics import compute_osr_metrics, print_metrics


# ── 语义距离梯度未知类定义 ────────────────────────────────────────────
# 每层需要手动给出疾病-作物对及 WordNet 路径
SEMANTIC_GRADIENT = {
    "d0_same_genus": {
        "distance": 0,
        "description": "同属 (Oryza) — 水稻其他部位或不同病菌株",
        "unknown_classes": [],  # 由 LOCO 实验填充
    },
    "d1_same_family": {
        "distance": 1,
        "description": "同科 (Poaceae) — 小麦、玉米等",
        "unknown_classes": {
            "Wheat_Leaf_Rust": "小麦叶锈病 (Puccinia triticina)",
            "Maize_NLB": "玉米大斑病 (Exserohilum turcicum)",
        },
    },
    "d2_same_order": {
        "distance": 2,
        "description": "同目 (Poales) — 香蕉等",
        "unknown_classes": {
            "Banana_Sigatoka": "香蕉黑条叶斑病 (Mycosphaerella fijiensis)",
        },
    },
    "d3_different_order": {
        "distance": 3,
        "description": "跨目 — 番茄、马铃薯等",
        "unknown_classes": {
            "Tomato_Early_Blight": "番茄早疫病 (Alternaria solani)",
            "Potato_Late_Blight": "马铃薯晚疫病 (Phytophthora infestans)",
        },
    },
}


@torch.no_grad()
def evaluate_semantic_level(model, preprocess, device, known_classes,
                            unknown_image_dir, prompt_dict):
    """
    对单个语义距离水平做 OSR 评估。

    Parameters
    ----------
    unknown_image_dir : Path — 未知类图像所在目录
    """
    from experiment_baseline import encode_text_prompts, encode_images, osr_inference

    data_root = DATA_DIR / "organized"

    # 编码文本
    text_features = encode_text_prompts(model, prompt_dict, known_classes, device)

    # 已知类测试图像
    known_images = []
    for cls in known_classes:
        cls_dir = data_root / "test" / cls
        if cls_dir.exists():
            known_images.extend([str(p) for p in cls_dir.glob("*.[jpJP][pnPN]*")])

    # 未知类图像
    unknown_images = []
    if isinstance(unknown_image_dir, Path) and unknown_image_dir.exists():
        unknown_images = [str(p) for p in unknown_image_dir.glob("*.[jpJP][pnPN]*")]
    elif isinstance(unknown_image_dir, list):
        for d in unknown_image_dir:
            p = Path(d)
            if p.exists():
                unknown_images.extend([str(x) for x in p.glob("*.[jpJP][pnPN]*")])

    if not unknown_images:
        print(f"    [WARN] No unknown images at this level")
        return None

    known_feat = encode_images(model, preprocess, known_images, device)
    unknown_feat = encode_images(model, preprocess, unknown_images, device)

    if known_feat is None or unknown_feat is None:
        return None

    scores_known, _ = osr_inference(known_feat.to(device), text_features)
    scores_unknown, _ = osr_inference(unknown_feat.to(device), text_features)

    metrics = compute_osr_metrics(scores_known, scores_unknown)
    metrics["n_unknown"] = len(unknown_images)
    return metrics


def fit_models(distances, aurocs):
    """拟合 6 种候选模型，返回 BIC"""
    X = np.array(distances).reshape(-1, 1)
    y = np.array(aurocs)
    n = len(y)
    results = {}

    # (a) 线性
    m = LinearRegression().fit(X, y)
    y_pred = m.predict(X)
    rss = np.sum((y - y_pred) ** 2)
    bic = n * np.log(rss / n) + 2 * np.log(n)  # 2 params
    results["linear"] = {"bic": bic, "r2": m.score(X, y), "params": [m.intercept_, m.coef_[0]]}

    # (b) 二次
    X2 = np.column_stack([X.ravel(), X.ravel() ** 2])
    m = LinearRegression().fit(X2, y)
    y_pred = m.predict(X2)
    rss = np.sum((y - y_pred) ** 2)
    bic = n * np.log(rss / n) + 3 * np.log(n)
    results["quadratic"] = {"bic": bic, "r2": m.score(X2, y), "params": [m.intercept_, m.coef_[0], m.coef_[1]]}

    # (c) 指数衰减: AUROC = a + g * exp(-lambda * d)
    from scipy.optimize import curve_fit
    try:
        def exp_decay(d, a, g, lam):
            return a + g * np.exp(-lam * d)
        popt, _ = curve_fit(exp_decay, X.ravel(), y, p0=[0.5, 0.5, 0.5], maxfev=10000)
        y_pred = exp_decay(X.ravel(), *popt)
        rss = np.sum((y - y_pred) ** 2)
        bic = n * np.log(rss / n) + 3 * np.log(n)
        results["exp_decay"] = {"bic": bic, "r2": 1 - rss / np.sum((y - y.mean()) ** 2), "params": popt.tolist()}
    except Exception:
        results["exp_decay"] = {"bic": float("inf"), "r2": 0, "params": []}

    # (d) 对数衰减
    try:
        Xlog = np.log(np.array(distances) + 1).reshape(-1, 1)
        m = LinearRegression().fit(Xlog, y)
        y_pred = m.predict(Xlog)
        rss = np.sum((y - y_pred) ** 2)
        bic = n * np.log(rss / n) + 2 * np.log(n)
        results["log_decay"] = {"bic": bic, "r2": m.score(Xlog, y), "params": [m.intercept_, m.coef_[0]]}
    except Exception:
        results["log_decay"] = {"bic": float("inf"), "r2": 0, "params": []}

    return results


def davies_test(distances, aurocs):
    """Davies 断点检验"""
    from scipy.stats import f
    X = np.array(distances)
    y = np.array(aurocs)
    n = len(y)

    # 对所有可能断点计算 F
    best_f = 0
    best_bp = None
    for i in range(2, n - 1):  # 断点在索引 i (至少 2 个点在一侧)
        bp = X[i]
        X_left = X[:i].reshape(-1, 1)
        y_left = y[:i]
        X_right = X[i:].reshape(-1, 1)
        y_right = y[i:]

        m_seg = LinearRegression().fit(
            np.column_stack([X, (X - bp) * (X > bp)]), y
        )
        rss_seg = np.sum((y - m_seg.predict(
            np.column_stack([X, (X - bp) * (X > bp)])
        )) ** 2)

        m_lin = LinearRegression().fit(X.reshape(-1, 1), y)
        rss_lin = np.sum((y - m_lin.predict(X.reshape(-1, 1))) ** 2)

        if rss_seg > 0:
            f_stat = ((rss_lin - rss_seg) / 1) / (rss_seg / (n - 3))
            if f_stat > best_f:
                best_f = f_stat
                best_bp = bp

    if best_bp is not None:
        p_value = 1 - f.cdf(best_f, 1, n - 3)
        return {"breakpoint": float(best_bp), "f_stat": float(best_f), "p_value": float(p_value)}
    return None


def run_semantic_gradient():
    """运行语义距离梯度实验"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"加载 CLIP {CLIP_MODEL} on {device}...")
    model, preprocess = clip_load(CLIP_MODEL, device=device)
    model.eval()

    # 已知类: 全部 6 类（不含伪未知）
    known_classes = KNOWN_CLASSES[:]  # 全部已知类

    prompt_configs = {
        "G1_coarse": PROMPTS_G1,
        "G2_medium": PROMPTS_G2,
        "G3_fine": PROMPTS_G3,
    }

    all_results = {}
    distance_values = []
    auroc_values = []

    print("\n=== 语义距离梯度实验 ===\n")

    for level_name, level_info in SEMANTIC_GRADIENT.items():
        d = level_info["distance"]
        desc = level_info["description"]
        print(f"\n{'='*50}")
        print(f"语义距离 d={d}: {desc}")
        print(f"{'='*50}")

        unknown_classes = level_info.get("unknown_classes", {})
        if isinstance(unknown_classes, dict) and unknown_classes:
            # 需要外部数据
            unknown_dir = DATA_DIR / f"unknown_{level_name}"
            for prompt_name, prompt_dict in prompt_configs.items():
                metrics = evaluate_semantic_level(
                    model, preprocess, device,
                    known_classes, unknown_dir, prompt_dict
                )
                if metrics:
                    all_results[f"{prompt_name}__{level_name}"] = metrics
                    print(f"  {prompt_name}: AUROC={metrics['auroc']:.4f}")
                    if prompt_name == "G2_medium":
                        distance_values.append(d)
                        auroc_values.append(metrics["auroc"])
        elif level_name == "d0_same_genus":
            # LOCO 数据：使用基线实验中的 LOCO 结果
            baseline_file = OUTPUT_DIR / "baseline_results.json"
            if baseline_file.exists():
                with open(baseline_file, "r", encoding="utf-8") as f:
                    baseline = json.load(f)
                aurocs = []
                for key, val in baseline["all_results"].items():
                    if "G2_medium" in key:
                        aurocs.append(val["auroc"])
                if aurocs:
                    mean_auroc = np.mean(aurocs)
                    all_results[f"G2_medium__{level_name}"] = {"auroc": mean_auroc, "n_unknown": 0}
                    distance_values.append(d)
                    auroc_values.append(mean_auroc)
                    print(f"  G2_medium (LOCO均值): AUROC={mean_auroc:.4f}")

    # --- 断点检测 ---
    if len(distance_values) >= 3:
        print(f"\n{'='*60}")
        print("断点检测分析")
        print(f"{'='*60}")
        print(f"数据点: distance={distance_values}, auroc={[round(a, 4) for a in auroc_values]}")

        # 模型拟合
        model_fits = fit_models(distance_values, auroc_values)
        print("\n模型比较 (BIC, 越低越好):")
        for name, fit in sorted(model_fits.items(), key=lambda x: x[1]["bic"]):
            print(f"  {name:15s}: BIC={fit['bic']:.2f}, R²={fit['r2']:.4f}")

        best_model = min(model_fits, key=lambda m: model_fits[m]["bic"])
        print(f"\nBest model: {best_model}")

        # Davies 检验
        davies = davies_test(distance_values, auroc_values)
        if davies:
            print(f"\nDavies 断点检验:")
            print(f"  Breakpoint: {davies['breakpoint']:.2f}")
            print(f"  F-statistic: {davies['f_stat']:.2f}")
            print(f"  p-value: {davies['p_value']:.4f}")
            print(f"  结论: {'存在显著断点 (相变)' if davies['p_value'] < 0.05 else '无显著断点 (连续衰减)'}")

        # 保存
        results = {
            "distance_values": distance_values,
            "auroc_values": auroc_values,
            "model_comparison": {k: {kk: float(vv) if isinstance(vv, (np.floating, np.integer)) else vv
                                      for kk, vv in v.items()}
                                  for k, v in model_fits.items()},
            "best_model": best_model,
            "davies_test": davies,
            "all_results": {k: {kk: float(vv) if isinstance(vv, (np.floating, np.integer)) else vv
                                 for kk, vv in v.items()}
                             for k, v in all_results.items()},
        }
        results_file = OUTPUT_DIR / "semantic_gradient_results.json"
        with open(results_file, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\nResults saved to: {results_file}")
    else:
        print(f"\n[WARN] Not enough data points ({len(distance_values)}), skipping breakpoint test.")
        print("   需要补充 d1/d2/d3 的未知类数据。")


if __name__ == "__main__":
    run_semantic_gradient()
