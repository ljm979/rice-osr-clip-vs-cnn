# -*- coding: utf-8 -*-
"""Launch complete_metrics.py as detached process."""
import subprocess, sys

DETACHED_PROCESS = 0x00000008
CREATE_NO_WINDOW = 0x08000000
CREATE_NEW_PROCESS_GROUP = 0x00000200
flags = DETACHED_PROCESS | CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP

proc = subprocess.Popen(
    [sys.executable, "-X", "utf8", "complete_metrics.py"],
    cwd=r"D:\水稻数据集\文章\experiment",
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    stdin=subprocess.DEVNULL,
    creationflags=flags,
)
print(f"Launched PID: {proc.pid}")
print(f"Log: D:\\水稻数据集\\文章\\experiment\\complete_metrics.log")
