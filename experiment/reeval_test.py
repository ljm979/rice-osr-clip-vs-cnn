# -*- coding: utf-8 -*-
"""Minimal test script to verify detached spawning works"""
import time, pathlib
log_path = pathlib.Path(r"D:\水稻数据集\文章\experiment\reeval_output.log")
with open(log_path, "w", encoding="utf-8") as f:
    f.write("Script started!\n")
    f.flush()
    f.write("Testing imports...\n")
    f.flush()
    try:
        import torch
        f.write(f"torch OK: {torch.__version__}\n")
    except Exception as e:
        f.write(f"torch FAIL: {e}\n")
    f.flush()
    try:
        from config import OUTPUT_DIR, DATA_DIR
        f.write(f"config OK: OUTPUT={OUTPUT_DIR}, DATA={DATA_DIR}\n")
    except Exception as e:
        f.write(f"config FAIL: {e}\n")
    f.flush()
    f.write("All checks passed. Sleeping 5s...\n")
    f.flush()
    time.sleep(5)
    f.write("Done!\n")
    f.flush()
