# -*- coding: utf-8 -*-
"""Detached launcher — spawns experiment as independent child process"""
import subprocess
import os

cwd = r"D:\水稻数据集\文章\experiment"
python = r"D:\anaconda\python.exe"

# Use CREATE_NO_WINDOW to avoid console window, DETACHED_PROCESS to fully detach
# CREATE_NEW_PROCESS_GROUP to prevent Ctrl+C propagation
DETACHED_PROCESS = 0x00000008
CREATE_NO_WINDOW = 0x08000000
CREATE_NEW_PROCESS_GROUP = 0x00000200

flags = DETACHED_PROCESS | CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP

proc = subprocess.Popen(
    [python, "-X", "utf8", "cnn_osr_experiment.py"],
    cwd=cwd,
    stdout=open("cnn_output.log", "a"),
    stderr=open("cnn_error.log", "a"),
    stdin=subprocess.DEVNULL,
    creationflags=flags,
    close_fds=True,
)

print(f"Spawned PID: {proc.pid}")
print("Experiment running detached.")
