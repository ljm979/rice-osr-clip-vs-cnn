# -*- coding: utf-8 -*-
"""启动器 -- 所有输出重定向到 UTF-8 文件，避免 GBK 编码崩溃"""
import sys
import os
import time

os.environ["PYTHONIOENCODING"] = "utf-8"

LOG_FILE = os.path.join(os.path.dirname(__file__), "..", "experiment_log.txt")

# 关键：替换 stdout/stderr，只写文件不写原始 stdout
sys.stdout = open(LOG_FILE, "w", encoding="utf-8", buffering=1)
sys.stderr = sys.stdout

print(f"=== Baseline Experiment Start [{time.strftime('%Y-%m-%d %H:%M:%S')}] ===")
print(f"LOG: {LOG_FILE}")

from experiment_baseline import run_full_baseline

try:
    run_full_baseline()
    print(f"\n=== Baseline Experiment Done [{time.strftime('%Y-%m-%d %H:%M:%S')}] ===")
except Exception as e:
    import traceback
    print(f"\n!!! Experiment Error: {e}")
    traceback.print_exc()
    sys.exit(1)
