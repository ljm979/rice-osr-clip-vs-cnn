# -*- coding: utf-8 -*-
"""环境修复：解决 SSL + HuggingFace 网络问题，下载模型并验证"""

import os, sys, subprocess

# ── 1. 修复 SSL 证书路径 ────────────────────────────────────────────
if "SSL_CERT_FILE" in os.environ:
    if not os.path.exists(os.environ["SSL_CERT_FILE"]):
        print(f"⚠️  SSL_CERT_FILE 指向不存在的路径: {os.environ['SSL_CERT_FILE']}")
        del os.environ["SSL_CERT_FILE"]
        print("   已移除该环境变量")
else:
    print("✅ SSL_CERT_FILE 未设置，无需修复")

# ── 2. 设置 HuggingFace 镜像 ────────────────────────────────────────
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
print(f"✅ HF_ENDPOINT = {os.environ['HF_ENDPOINT']}")

# ── 3. 尝试下载模型 ─────────────────────────────────────────────────
print("\n尝试加载 CLIP ViT-B-32 (open_clip)...")
try:
    import open_clip
    import torch

    # 先尝试从 HF mirror 下载
    print("  尝试从 hf-mirror.com 下载...")
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k",
        cache_dir=os.path.join(os.path.dirname(__file__), "..", "model_cache")
    )
    print("  ✅ open_clip 模型加载成功！")

    # Quick test
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    from PIL import Image
    import numpy as np
    test_img = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
    img_tensor = preprocess(test_img).unsqueeze(0)
    with torch.no_grad():
        img_feat = model.encode_image(img_tensor)
        text_feat = model.encode_text(tokenizer(["a test rice leaf"]))
    print(f"  验证通过: image={img_feat.shape}, text={text_feat.shape}")

except Exception as e:
    print(f"  ❌ open_clip 失败: {e}")
    print("\n尝试备选方案: transformers...")
    try:
        # Fallback: use transformers
        from transformers import CLIPProcessor, CLIPModel
        import torch
        model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        print("  ✅ transformers CLIP 加载成功！")
        print("  注意: 需更新实验代码使用 transformers 接口")
    except Exception as e2:
        print(f"  ❌ transformers 也失败: {e2}")
        print("\n建议手动下载模型:")
        print("  1. 访问 https://hf-mirror.com/laion/CLIP-ViT-B-32-laion2B-s34B-b79K")
        print("  2. 下载 open_clip_pytorch_model.bin")
        print("  3. 放到 model_cache/ 目录下")

print("\n✅ 环境配置脚本完成")
