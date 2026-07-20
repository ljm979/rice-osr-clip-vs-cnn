# -*- coding: utf-8 -*-
"""启动器 v3 — 每次只跑一个 LOCO，跑完退出，手动逐个推进"""
import sys, os, json, time, gc
os.environ["PYTHONIOENCODING"] = "utf-8"

LOG_FILE = os.path.join(os.path.dirname(__file__), "..", "experiment_log.txt")
sys.stdout = open(LOG_FILE, "a", encoding="utf-8", buffering=1)
sys.stderr = sys.stdout

import numpy as np
import torch
from clip_adapter import load as clip_load, tokenize as clip_tokenize
from pathlib import Path
from config import *
from experiment_baseline import encode_text_prompts, encode_images, osr_inference, run_one_loco
from osr_metrics import compute_osr_metrics

CHECKPOINT_FILE = OUTPUT_DIR / "baseline_checkpoint.json"

def load_checkpoint():
    if CHECKPOINT_FILE.exists():
        with open(CHECKPOINT_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"completed": [], "results": {}}

def save_checkpoint(ckpt):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(CHECKPOINT_FILE, "w", encoding="utf-8") as f:
        json.dump(ckpt, f, ensure_ascii=False, indent=2)

print(f"\n=== Launcher v3 (single LOCO) [{time.strftime('%Y-%m-%d %H:%M:%S')}] ===")

device = "cpu"
print(f"Loading CLIP {CLIP_MODEL} on {device}...")
model, preprocess = clip_load(CLIP_MODEL, device=device)
model.eval()

data_root = DATA_DIR / "organized"
if not data_root.exists():
    print(f"[ERROR] Data dir not found: {data_root}")
    sys.exit(1)

prompt_configs = {
    "G1_coarse": PROMPTS_G1,
    "G2_medium": PROMPTS_G2,
    "G3_fine": PROMPTS_G3,
}

loco_configs = []
for held_out in KNOWN_CLASSES:
    known = [c for c in KNOWN_CLASSES if c != held_out]
    test_dir = data_root / "test" / held_out
    if test_dir.exists() and list(test_dir.glob("*.[jpJP][pnPN]*")):
        loco_configs.append({"name": f"LOCO_{held_out}", "known": known, "unknown": held_out})

ckpt = load_checkpoint()
completed = set(ckpt["completed"])
all_results = ckpt["results"]

# Find the first uncompleted task
target = None
for prompt_name, prompt_dict in prompt_configs.items():
    for loco in loco_configs:
        task_key = f"{prompt_name}__{loco['name']}"
        if task_key not in completed:
            target = (prompt_name, prompt_dict, loco, task_key)
            break
    if target:
        break

if target is None:
    print("\nAll tasks complete! Nothing to do.")
    # Write final results
    results_file = OUTPUT_DIR / "baseline_results.json"
    summary = {}
    for prompt_name in prompt_configs:
        aurocs = []
        for loco in loco_configs:
            key = f"{prompt_name}__{loco['name']}"
            if key in all_results and not np.isnan(all_results[key].get("auroc", float("nan"))):
                aurocs.append(all_results[key]["auroc"])
        if aurocs:
            summary[prompt_name] = {"mean_auroc": float(np.mean(aurocs)), "std_auroc": float(np.std(aurocs)), "n": len(aurocs)}
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump({"all_results": all_results, "summary": summary, "config": {"model": CLIP_MODEL, "known_classes": KNOWN_CLASSES, "num_repeats": NUM_REPEATS, "loco_configs": [l["name"] for l in loco_configs]}}, f, ensure_ascii=False, indent=2)
    print(f"Results saved: {results_file}")
    if CHECKPOINT_FILE.exists():
        CHECKPOINT_FILE.unlink()
    sys.exit(0)

prompt_name, prompt_dict, loco, task_key = target

total_tasks = len(prompt_configs) * len(loco_configs)
remaining = total_tasks - len(completed)
print(f"Progress: {len(completed)}/{total_tasks} done, {remaining} remaining")
print(f"\n>>> Running: {prompt_name} / {loco['name']} <<<")
print(f"    Known ({len(loco['known'])}): {loco['known']}")
print(f"    Unknown: {loco['unknown']}")

# --- Run one LOCO ---
repeat_metrics = []
for rep in range(NUM_REPEATS):
    seed = RANDOM_SEED + rep * 100 + loco_configs.index(loco)
    try:
        metrics = run_one_loco(
            model, preprocess, device,
            loco["known"], loco["unknown"],
            prompt_dict, data_root, seed=seed
        )
        if not np.isnan(metrics["auroc"]):
            repeat_metrics.append(metrics)
            print(f"    Rep {rep+1}/{NUM_REPEATS}: AUROC={metrics['auroc']:.4f}")
        else:
            print(f"    Rep {rep+1}/{NUM_REPEATS}: FAILED (NaN)")
    except Exception as e:
        print(f"    Rep {rep+1}/{NUM_REPEATS}: CRASH {e}")
    gc.collect()

if repeat_metrics:
    avg_metrics = {}
    for key in repeat_metrics[0].keys():
        vals = [m[key] for m in repeat_metrics]
        avg_metrics[key] = float(np.mean(vals))
        avg_metrics[f"{key}_std"] = float(np.std(vals))
    all_results[task_key] = avg_metrics
    print(f"  => AUROC: {avg_metrics['auroc']:.4f} +/- {avg_metrics['auroc_std']:.4f}")
else:
    print(f"  => ALL FAILED")
    all_results[task_key] = {"auroc": float("nan"), "_error": "all repeats failed"}

# Save checkpoint
completed.add(task_key)
ckpt["completed"] = list(completed)
ckpt["results"] = all_results
save_checkpoint(ckpt)

# Aggressive cleanup
del model, preprocess
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

print(f"Done. {len(completed)}/{total_tasks} complete. Run again for next LOCO.")
print(f"{'='*60}\n")
