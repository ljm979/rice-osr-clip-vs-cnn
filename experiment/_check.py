import subprocess, sys
result = subprocess.run(
    'tasklist /FI "IMAGENAME eq python.exe" /FO CSV',
    shell=True, capture_output=True, text=True
)
lines = [l for l in result.stdout.strip().split('\n') if l]
print(f"Python processes: {len(lines)-1}")
for l in lines:
    if 'python' in l.lower():
        print(l)

# Also check log file
import os
log = r"C:\Users\lenovo\Desktop\水稻数据集\文章\experiment_log.txt"
size = os.path.getsize(log)
mtime = os.path.getmtime(log)
import time
print(f"\nLog file: {size} bytes, modified: {time.ctime(mtime)}")
print(f"Seconds since last mod: {time.time() - mtime:.0f}")
