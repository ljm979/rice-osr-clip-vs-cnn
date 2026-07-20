"""Smoke test — 快速验证实验管线是否能跑通"""
import sys, time
sys.path.insert(0, r"C:\Users\lenovo\Desktop\水稻数据集\文章\experiment")

import torch, numpy as np
from pathlib import Path
from clip_adapter import load as clip_load, tokenize as clip_tokenize
from config import *
from experiment_baseline import load_clip, encode_text_prompts, encode_images, osr_inference
from osr_metrics import compute_osr_metrics, print_metrics

print("=" * 50)
print("Smoke Test: 单 LOCO × 单 G × 单次")
print("=" * 50)

# 1. 加载 CLIP
model, preprocess, device = load_clip()

# 2. 测试单配置: LOCO-Neck_Blast, G2_medium
known = ["Brown_Spot", "Leaf_Blast", "Bacterial_Blight", "Tungro", "Healthy"]
unknown = "Neck_Blast"
prompt_dict = PROMPTS_G2
data_root = DATA_DIR / "organized"

# 3. 编码文本
print("\n编码文本提示...")
text_features = encode_text_prompts(model, prompt_dict, known, device)
print(f"  Text features: {text_features.shape}")

# 4. 编码图像
print("\n编码已知类测试图像...")
known_images = []
for cls in known:
    cls_dir = data_root / "test" / cls
    known_images.extend([str(p) for p in cls_dir.glob("*.[jpJP][pnPN]*")])
print(f"  已知类图像: {len(known_images)} 张")

unknown_dir = data_root / "test" / unknown
unknown_images = [str(p) for p in unknown_dir.glob("*.[jpJP][pnPN]*")]
print(f"  未知类图像: {len(unknown_images)} 张")

t0 = time.time()
known_feat = encode_images(model, preprocess, known_images, device)
unknown_feat = encode_images(model, preprocess, unknown_images, device)
t_enc = time.time() - t0
total_images = len(known_images) + len(unknown_images)
print(f"  编码耗时: {t_enc:.0f} 秒 ({total_images} 张, {total_images/t_enc:.1f} img/s)")

if known_feat is None or unknown_feat is None:
    print("❌ 图像编码失败！")
    sys.exit(1)

# 5. OSR 推理
scores_known, preds_known = osr_inference(known_feat.to(device), text_features)
scores_unknown, _ = osr_inference(unknown_feat.to(device), text_features)

# 6. 评估
metrics = compute_osr_metrics(scores_known, scores_unknown)
print("\n=== OSR 评估结果 ===")
print_metrics(metrics)

# 7. 检查: AUROC 应该在 0.3~0.9 之间
if np.isnan(metrics["auroc"]):
    print(f"\n❌ AUROC = NaN，存在错误")
elif abs(metrics["auroc"] - 0.5) < 0.02:
    print(f"\n⚠️  AUROC ≈ 0.5（随机水平），模型可能未学到语义信息")
elif metrics["auroc"] > 0.95:
    print(f"\n⚠️  AUROC > 0.95（近乎完美），检查是否数据泄露")
else:
    print(f"\n✅ Smoke test 通过！AUROC={metrics['auroc']:.4f}")

elapsed = time.time() - t0
n_loco, n_g, n_rep = 6, 3, 5
est_minutes = elapsed * n_loco * n_g * n_rep / 60
print(f"\n单次评估耗时: {elapsed:.0f} 秒")
print(f"完整基线预估: {est_minutes:.0f} 分钟 (CPU)")
