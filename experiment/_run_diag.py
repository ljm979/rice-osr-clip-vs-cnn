# -*- coding: utf-8 -*-
import sys, os
os.environ["PYTHONIOENCODING"] = "utf-8"

LOG = os.path.join(os.path.dirname(__file__), "..", "diagnose_log.txt")

class Tee:
    def __init__(self, filename):
        self.file = open(filename, "w", encoding="utf-8", buffering=1)
        self.stdout = sys.stdout
    def write(self, data):
        self.file.write(data)
        self.stdout.write(data)
    def flush(self):
        self.file.flush()
        self.stdout.flush()

sys.stdout = Tee(LOG)
sys.stderr = sys.stdout

# Run the actual diagnosis
import _diagnose
