# -*- coding: utf-8 -*-
"""诊断脚本：逐步骤排查基线实验崩溃原因"""
import sys, time, traceback, os
os.environ["PYTHONIOENCODING"] = "utf-8"
sys.path.insert(0, r"C:\Users\lenovo\Desktop\水稻数据集\文章\experiment")

from pathlib import Path

print("[1] 导入模块...")
try:
    from clip_adapter import load as clip_load, tokenize as clip_tokenize
    from config import *
    import torch, numpy as np
    from PIL import Image
    print("   ✅ 导入成功")
except Exception as e:
    print(f"   ❌ 导入失败: {e}")
    traceback.print_exc()
    sys.exit(1)

print(f"\n[2] 配置检查...")
print(f"   DATA_DIR: {DATA_DIR}")
print(f"   DATA_DIR exists: {DATA_DIR.exists()}")
print(f"   organized dir: {DATA_DIR / 'organized'}")
print(f"   organized exists: {(DATA_DIR / 'organized').exists()}")
print(f"   KNOWN_CLASSES: {KNOWN_CLASSES}")
print(f"   CLIP_MODEL: {CLIP_MODEL}")
print(f"   NUM_REPEATS: {NUM_REPEATS}")

print(f"\n[3] 加载 CLIP...")
try:
    model, preprocess = clip_load(CLIP_MODEL, device="cpu")
    model.eval()
    print("   ✅ 加载成功")
except Exception as e:
    print(f"   ❌ 加载失败: {e}")
    traceback.print_exc()
    sys.exit(1)

data_root = DATA_DIR / "organized"

print(f"\n[4] 检查 test 目录...")
for cls in KNOWN_CLASSES:
    test_dir = data_root / "test" / cls
    exists = test_dir.exists()
    num_files = len(list(test_dir.glob("*.[jpJP][pnPN]*"))) if exists else 0
    print(f"   {cls}: exists={exists}, files={num_files}")

print(f"\n[5] 测试文本编码...")
try:
    known = [c for c in KNOWN_CLASSES if c != "Brown_Spot"]
    prompts = [PROMPTS_G2[c] for c in known]
    print(f"   prompts: {prompts}")
    text_tokens = clip_tokenize(prompts)
    print(f"   tokens shape: {text_tokens.shape}")
    with torch.no_grad():
        text_features = model.encode_text(text_tokens)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    print(f"   text features: {text_features.shape}")
    print("   ✅ 文本编码成功")
except Exception as e:
    print(f"   ❌ 文本编码失败: {e}")
    traceback.print_exc()

print(f"\n[6] 测试图像编码 (前3张)...")
try:
    test_dir = data_root / "test" / "Brown_Spot"
    images = list(test_dir.glob("*.[jpJP][pnPN]*"))[:3]
    print(f"   images: {images}")
    for p in images:
        try:
            img = Image.open(p).convert("RGB")
            print(f"   {p.name}: size={img.size}, mode={img.mode}")
            processed = preprocess(img)
            print(f"     processed shape: {processed.shape}")
        except Exception as e:
            print(f"   ❌ {p.name}: {e}")
    print("   ✅ 图像加载成功")
except Exception as e:
    print(f"   ❌ 图像加载失败: {e}")
    traceback.print_exc()

print(f"\n[7] 测试批量编码...")
try:
    all_images = list(test_dir.glob("*.[jpJP][pnPN]*"))
    print(f"   总图像: {len(all_images)} 张")
    valid = []
    for p in all_images[:10]:
        try:
            img = preprocess(Image.open(p).convert("RGB"))
            valid.append(img)
        except Exception as e:
            print(f"   ⚠️ 跳过: {p.name} ({e})")
    if valid:
        batch = torch.stack(valid)
        with torch.no_grad():
            features = model.encode_image(batch)
            features = features / features.norm(dim=-1, keepdim=True)
        print(f"   features shape: {features.shape}")
        print("   ✅ 批量编码成功")
    else:
        print("   ❌ 无有效图像")
except Exception as e:
    print(f"   ❌ 批量编码失败: {e}")
    traceback.print_exc()

print(f"\n[8] 测试 OSR 推理...")
try:
    from osr_metrics import compute_osr_metrics
    # 模拟数据
    s_known = np.random.rand(100) * 0.5 + 0.3
    s_unknown = np.random.rand(100) * 0.3
    m = compute_osr_metrics(s_known, s_unknown)
    print(f"   AUROC: {m['auroc']:.4f}")
    print("   ✅ OSR 推理成功")
except Exception as e:
    print(f"   ❌ OSR 推理失败: {e}")
    traceback.print_exc()

print(f"\n=== 诊断完成 ===")
