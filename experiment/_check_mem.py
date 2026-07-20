# -*- coding: utf-8 -*-
"""Check system memory and top processes via Python + PowerShell."""
import subprocess, json, sys

def get_top_processes(n=12):
    cmd = (
        'Get-Process | Sort-Object WorkingSet64 -Descending | '
        'Select-Object -First ' + str(n) + ' Name, Id, '
        '@{N="Mem";E={[math]::Round($_.WorkingSet64/1MB)}} | '
        'ConvertTo-Json'
    )
    out = subprocess.run(
        ['powershell', '-NoProfile', '-Command', cmd],
        capture_output=True, text=True, timeout=15
    )
    if out.stdout.strip():
        procs = json.loads(out.stdout)
        if isinstance(procs, dict):
            procs = [procs]
        return procs
    return []

def get_system_memory():
    cmd = (
        '$os = Get-CimInstance Win32_OperatingSystem; '
        '$total = [math]::Round($os.TotalVisibleMemorySize/1MB); '
        '$free = [math]::Round($os.FreePhysicalMemory/1MB); '
        'Write-Host "$free $total"'
    )
    out = subprocess.run(
        ['powershell', '-NoProfile', '-Command', cmd],
        capture_output=True, text=True, timeout=15
    )
    parts = out.stdout.strip().split()
    if len(parts) >= 2:
        return int(parts[0]), int(parts[1])
    return None, None

if __name__ == "__main__":
    free, total = get_system_memory()
    if total:
        print(f"Memory: {free} GB free / {total} GB total ({free*100//total}% available)")

    procs = get_top_processes()
    if procs:
        total_mem = sum(p['Mem'] for p in procs)
        print(f"\nTop {len(procs)} processes ({total_mem:.0f} MB total):")
        for p in procs:
            print(f"  {p['Name']:30s} PID={p['Id']:6d}  {p['Mem']:6.0f} MB")
    else:
        print("No process data available")
