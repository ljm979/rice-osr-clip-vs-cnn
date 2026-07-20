# -*- coding: utf-8 -*-
"""Kill v1 experiment if running, then launch v2 detached."""
import subprocess, os, sys, time

cwd = r"C:\Users\lenovo\Desktop\水稻数据集\文章\experiment"
python = r"D:\anaconda\python.exe"
log_file = r"C:\Users\lenovo\Desktop\水稻数据集\文章\experiment_log.txt"

# 1. Check for running python processes
print("Checking for running python.exe...")
result = subprocess.run(
    ["tasklist", "/FI", "IMAGENAME eq python.exe", "/FO", "CSV", "/NH"],
    capture_output=True, text=True, timeout=10
)
lines = [l for l in result.stdout.strip().split('\n') if l.strip()]
print(f"Found {len(lines)} python process(es):")
for l in lines:
    print(f"  {l}")

# 2. Check current log file status
print(f"\nLog file size: {os.path.getsize(log_file)} bytes")
print(f"Log file modified: {time.ctime(os.path.getmtime(log_file))}")

# 3. Kill python processes that are running the experiment
killed = 0
for l in lines:
    parts = l.replace('"', '').split(',')
    if len(parts) >= 2:
        pid = parts[1].strip()
        try:
            pid_int = int(pid)
            # Don't kill ourselves
            if pid_int != os.getpid():
                subprocess.run(["taskkill", "/PID", pid, "/F"], capture_output=True, timeout=5)
                print(f"Killed PID {pid}")
                killed += 1
        except:
            pass

if killed == 0:
    print("No experiment processes to kill.")

# 4. Wait a moment
time.sleep(2)

# 5. Launch v2
print("\nLaunching v2 launcher...")
DETACHED_PROCESS = 0x00000008
CREATE_NO_WINDOW = 0x08000000
CREATE_NEW_PROCESS_GROUP = 0x00000200

proc = subprocess.Popen(
    [python, "-X", "utf8", "launcher_v2.py"],
    cwd=cwd,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    stdin=subprocess.DEVNULL,
    creationflags=DETACHED_PROCESS | CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP,
)
print(f"v2 launched: PID={proc.pid}")
print("Done.")
