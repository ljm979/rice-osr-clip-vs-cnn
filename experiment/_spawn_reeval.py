# -*- coding: utf-8 -*-
"""Detached launcher — spawns reeval_full_metrics.py as independent child process"""
import subprocess
import os

cwd = r"D:\水稻数据集\文章\experiment"
python = r"D:\anaconda\python.exe"

DETACHED_PROCESS = 0x00000008
CREATE_NO_WINDOW = 0x08000000
CREATE_NEW_PROCESS_GROUP = 0x00000200

flags = DETACHED_PROCESS | CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP

proc = subprocess.Popen(
    [python, "-X", "utf8", "reeval_full_metrics.py"],
    cwd=cwd,
    stdout=open("reeval_output.log", "a"),
    stderr=open("reeval_error.log", "a"),
    stdin=subprocess.DEVNULL,
    creationflags=flags,
    close_fds=True,
)

print(f"Spawned PID: {proc.pid}")
print("Re-evaluation running detached.")
print(f"Monitor: D:\\水稻数据集\\文章\\experiment\\reeval_output.log")
