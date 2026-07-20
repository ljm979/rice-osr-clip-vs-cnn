# -*- coding: utf-8 -*-
"""Diagnose why LOCO_Healthy hangs"""
import os, sys
from pathlib import Path
from PIL import Image

data_dir = Path(r"C:\Users\lenovo\Desktop\水稻数据集\图片\organized\test")
healthy_dir = data_dir / "Healthy"

print(f"Checking: {healthy_dir}")
print(f"Exists: {healthy_dir.exists()}")
print(f"Is dir: {healthy_dir.is_dir()}")

if healthy_dir.exists():
    files = list(healthy_dir.glob("*.[jpJP][pnPN]*"))
    print(f"Image files: {len(files)}")

    # Check first 5 and last 5 images
    for i, f in enumerate(files[:5]):
        try:
            img = Image.open(f).convert("RGB")
            print(f"  [{i}] OK: {f.name} size={img.size}")
        except Exception as e:
            print(f"  [{i}] CORRUPT: {f.name} - {e}")

    if len(files) > 5:
        print(f"  ... ({len(files) - 10} more) ...")
        for i, f in enumerate(files[-5:]):
            try:
                img = Image.open(f).convert("RGB")
                print(f"  [{len(files)-5+i}] OK: {f.name} size={img.size}")
            except Exception as e:
                print(f"  [{len(files)-5+i}] CORRUPT: {f.name} - {e}")

    # Check for non-image files
    others = list(healthy_dir.glob("*"))
    non_img = [f for f in others if f.suffix.lower() not in ('.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff')]
    if non_img:
        print(f"\nNon-image files: {len(non_img)}")
        for f in non_img[:10]:
            print(f"  {f.name} ({f.suffix})")
else:
    print("Directory does not exist!")
    # Check parent
    print(f"\nParent exists: {data_dir.exists()}")
    if data_dir.exists():
        subdirs = list(data_dir.iterdir())
        print(f"Subdirs: {[d.name for d in subdirs]}")
