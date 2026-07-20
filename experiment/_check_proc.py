import subprocess, sys
result = subprocess.run(
    'tasklist /FI "IMAGENAME eq python.exe" /FO CSV',
    shell=True, capture_output=True, text=True
)
lines = result.stdout.strip().split('\n')
print(f"Python processes: {len(lines)-1}")
for l in lines:
    print(l)
