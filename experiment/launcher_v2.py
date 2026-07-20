# -*- coding: utf-8 -*-
"""启动器 v2 — 逐 LOCO 增量保存，崩溃不丢数据"""
import sys, os, json, time, gc
os.environ["PYTHONIOENCODING"] = "utf-8"

LOG_FILE = os.path.join(os.path.dirname(__file__), "..", "experiment_log.txt")
sys.stdout = open(LOG_FILE, "w", encoding="utf-8", buffering=1)
sys.stderr = sys.stdout

import numpy as np
import torch
from clip_adapter import load as clip_load, tokenize as clip_tokenize
from pathlib import Path
from config import *
from experiment_baseline import encode_text_prompts, encode_images, osr_inference, run_one_loco
from osr_metrics import compute_osr_metrics

CHECKPOINT_FILE = OUTPUT_DIR / "baseline_checkpoint.json"
RESULTS_FILE = OUTPUT_DIR / "baseline_results.json"

def load_checkpoint():
    if CHECKPOINT_FILE.exists():
        with open(CHECKPOINT_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"completed": [], "results": {}}

def save_checkpoint(ckpt):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(CHECKPOINT_FILE, "w", encoding="utf-8") as f:
        json.dump(ckpt, f, ensure_ascii=False, indent=2)

print(f"=== Baseline Experiment v2 [{time.strftime('%Y-%m-%d %H:%M:%S')}] ===")
print(f"Incremental save: {CHECKPOINT_FILE}")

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
    else:
        print(f"  [WARN] Skipping {held_out}: test dir empty")

# Load checkpoint
ckpt = load_checkpoint()
completed = set(ckpt["completed"])
all_results = ckpt["results"]

total = len(prompt_configs) * len(loco_configs)
done_before = len(completed)
print(f"\nExperiment: {len(prompt_configs)} prompts x {len(loco_configs)} LOCO x {NUM_REPEATS} repeats")
print(f"Total: {total} evaluations, {done_before} already done\n")

start_time = time.time()

try:
    for prompt_name, prompt_dict in prompt_configs.items():
        print(f"\n{'='*50}")
        print(f"Prompt: {prompt_name}")
        print(f"{'='*50}")

        for loco_idx, loco in enumerate(loco_configs):
            task_key = f"{prompt_name}__{loco['name']}"

            if task_key in completed:
                print(f"  [{loco_idx+1}/{len(loco_configs)}] {loco['name']} -- SKIP (already done)")
                continue

            print(f"\n  [{loco_idx+1}/{len(loco_configs)}] {loco['name']}")
            print(f"    Known ({len(loco['known'])}): {loco['known']}")
            print(f"    Unknown: {loco['unknown']}")

            repeat_metrics = []
            for rep in range(NUM_REPEATS):
                seed = RANDOM_SEED + rep * 100 + loco_idx
                try:
                    metrics = run_one_loco(
                        model, preprocess, device,
                        loco["known"], loco["unknown"],
                        prompt_dict, data_root, seed=seed
                    )
                    if not np.isnan(metrics["auroc"]):
                        repeat_metrics.append(metrics)
                except Exception as e:
                    print(f"    [ERROR] Repeat {rep+1} failed: {e}")
                    import traceback
                    traceback.print_exc()

            if repeat_metrics:
                avg_metrics = {}
                for key in repeat_metrics[0].keys():
                    vals = [m[key] for m in repeat_metrics]
                    avg_metrics[key] = float(np.mean(vals))
                    avg_metrics[f"{key}_std"] = float(np.std(vals))
                all_results[task_key] = avg_metrics
                print(f"    AUROC: {avg_metrics['auroc']:.4f} +/- {avg_metrics['auroc_std']:.4f}")
            else:
                print(f"    [ERROR] All repeats failed")
                all_results[task_key] = {"auroc": float("nan")}

            # SAVE IMMEDIATELY
            completed.add(task_key)
            ckpt["completed"] = list(completed)
            ckpt["results"] = all_results
            save_checkpoint(ckpt)

            # Memory cleanup between LOCOs
            gc.collect()

    # All done
    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"All evaluations complete! Elapsed: {elapsed:.0f}s")
    print(f"{'='*60}")

    # Summary
    print("\n--- Summary by Prompt ---")
    summary = {}
    for prompt_name in prompt_configs:
        aurocs = []
        for loco in loco_configs:
            key = f"{prompt_name}__{loco['name']}"
            if key in all_results and not np.isnan(all_results[key].get("auroc", float("nan"))):
                aurocs.append(all_results[key]["auroc"])
        if aurocs:
            mean_auroc = float(np.mean(aurocs))
            std_auroc = float(np.std(aurocs))
            summary[prompt_name] = {"mean_auroc": mean_auroc, "std_auroc": std_auroc, "n": len(aurocs)}
            print(f"  {prompt_name}: AUROC = {mean_auroc:.4f} +/- {std_auroc:.4f} (n={len(aurocs)})")

    # Save final
    final = {
        "all_results": all_results,
        "summary": summary,
        "config": {
            "model": CLIP_MODEL,
            "known_classes": KNOWN_CLASSES,
            "num_repeats": NUM_REPEATS,
            "loco_configs": [l["name"] for l in loco_configs],
        }
    }
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(final, f, ensure_ascii=False, indent=2)
    print(f"\nFinal results saved: {RESULTS_FILE}")

    # Clean up checkpoint
    if CHECKPOINT_FILE.exists():
        CHECKPOINT_FILE.unlink()

except KeyboardInterrupt:
    print(f"\nInterrupted. Progress saved to {CHECKPOINT_FILE}")
    print(f"Completed: {len(completed)}/{total}")
    sys.exit(0)
except Exception as e:
    print(f"\n[FATAL] {e}")
    import traceback
    traceback.print_exc()
    print(f"Progress saved to {CHECKPOINT_FILE}")
    print(f"Completed: {len(completed)}/{total}")
    sys.exit(1)
