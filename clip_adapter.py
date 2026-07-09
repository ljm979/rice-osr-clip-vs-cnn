# -*- coding: utf-8 -*-
"""CLIP 兼容适配层 —— 自动处理网络问题，提供与 OpenAI CLIP 相同的接口"""

import os, sys

# ── 环境修复 ─────────────────────────────────────────────────────────
# 修复 SSL 证书路径问题
if "SSL_CERT_FILE" in os.environ:
    if not os.path.exists(os.environ["SSL_CERT_FILE"]):
        del os.environ["SSL_CERT_FILE"]

# 设置 HuggingFace 国内镜像
if "HF_ENDPOINT" not in os.environ:
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import torch
import open_clip

# ── 模型映射 ─────────────────────────────────────────────────────────
_MODEL_MAP = {
    "ViT-B/32": ("ViT-B-32", "laion2b_s34b_b79k"),
    "ViT-B/16": ("ViT-B-16", "laion2b_s34b_b88k"),
    "ViT-L/14": ("ViT-L-14", "laion2b_s32b_b82k"),
}

_CACHED = {}
_MODEL_CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "model_cache")
os.makedirs(_MODEL_CACHE_DIR, exist_ok=True)


def load(model_name="ViT-B/32", device="cpu"):
    """
    加载 CLIP 模型 (兼容 OpenAI CLIP 接口)

    Returns
    -------
    model, preprocess
        model 有 encode_image() 和 encode_text() 方法
    """
    if model_name in _CACHED:
        model, preprocess, tokenizer = _CACHED[model_name]
        model = model.to(device)
        return model, preprocess

    if model_name not in _MODEL_MAP:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(_MODEL_MAP.keys())}")

    oc_model, oc_pretrained = _MODEL_MAP[model_name]
    print(f"  加载 open_clip: {oc_model} (pretrained={oc_pretrained})")

    try:
        model, _, preprocess = open_clip.create_model_and_transforms(
            oc_model, pretrained=oc_pretrained, cache_dir=_MODEL_CACHE_DIR
        )
    except Exception as e:
        print(f"  [WARN] Auto-download failed: {e}")
        print(f"  尝试使用本地缓存: {_MODEL_CACHE_DIR}")
        print(f"  如无缓存，请手动运行: python setup_env.py")
        raise

    tokenizer = open_clip.get_tokenizer(oc_model)
    model = model.to(device)
    model.eval()

    _CACHED[model_name] = (model, preprocess, tokenizer)
    return model, preprocess


def tokenize(texts):
    """
    Tokenize 文本列表 (兼容 clip.tokenize)

    Parameters
    ----------
    texts : list[str]

    Returns
    -------
    torch.Tensor [N, 77] — tokenized text tensor
    """
    if "ViT-B/32" in _CACHED:
        _, _, tokenizer = _CACHED["ViT-B/32"]
    elif "ViT-L/14" in _CACHED:
        _, _, tokenizer = _CACHED["ViT-L/14"]
    else:
        tokenizer = open_clip.get_tokenizer("ViT-B-32")
    return tokenizer(texts)
