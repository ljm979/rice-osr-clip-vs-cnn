# -*- coding: utf-8 -*-
"""Lightweight memory monitor for long-running DINOv2 cells."""
import subprocess, time, os, sys

LOG = os.path.join(os.path.dirname(__file__), "baseline_dinov2.log")
CHECK_INTERVAL = 1800  # 30 min
WARN_MB = 28000        # 28 GB — warn before hitting 32 GB limit


def log(msg):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(msg + "\n")
        f.flush()


def get_mem(pid):
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             f"(Get-Process -Id {pid} -ErrorAction Stop).WorkingSet64 / 1MB"],
            capture_output=True, text=True, timeout=15)
        return float(out.stdout.strip())
    except Exception:
        return None


if __name__ == "__main__":
    pid = int(sys.argv[1])
    log(f"[mem_watch] Monitoring PID {pid} every {CHECK_INTERVAL}s, warn at {WARN_MB}MB")
    while True:
        time.sleep(CHECK_INTERVAL)
        mem = get_mem(pid)
        if mem is None:
            log("[mem_watch] Process gone, exiting")
            break
        if mem > WARN_MB:
            log(f"[mem_watch] WARNING: memory {mem:.0f} MB exceeds {WARN_MB} MB threshold!")
        else:
            log(f"[mem_watch] OK: {mem:.0f} MB / {WARN_MB} MB")
