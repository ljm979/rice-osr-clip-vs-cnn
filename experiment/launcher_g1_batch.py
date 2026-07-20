# -*- coding: utf-8 -*-
"""批量跑完所有剩余 G1 LOCO"""
import sys, os, json, time, gc
os.environ["PYTHONIOENCODING"] = "utf-8"

LOG_FILE = os.path.join(os.path.dirname(__file__), "..", "experiment_log.txt")
sys.stdout = open(LOG_FILE, "a", encoding="utf-8", buffering=1)
sys.stderr = sys.stdout

import numpy as np
import torch
from clip_adapter import load as clip_load, tokenize as clip_tokenize
from config import *
from experiment_baseline import encode_images, osr_inference
from osr_metrics import compute_osr_metrics

CHECKPOINT_FILE = OUTPUT_DIR / "g1_rerun_checkpoint.json"
RESULTS_FILE = OUTPUT_DIR / "baseline_results.json"
device = "cpu"
data_root = DATA_DIR / "organized"
LOCO_TARGETS = ["Brown_Spot", "Leaf_Blast", "Neck_Blast", "Bacterial_Blight", "Tungro"]
NUM_REPEATS = 5


def load_checkpoint():
    if CHECKPOINT_FILE.exists():
        with open(CHECKPOINT_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"completed": [], "results": {}}

def save_checkpoint(ckpt):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(CHECKPOINT_FILE, "w", encoding="utf-8") as f:
        json.dump(ckpt, f, ensure_ascii=False, indent=2)


@torch.no_grad()
def eval_loco(model, preprocess, known_classes, unknown_class, prompt_dict, seed):
    np.random.seed(seed)
    text_tokens = clip_tokenize([prompt_dict[c] for c in known_classes]).to(device)
    text_features = model.encode_text(text_tokens)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    known_images, unknown_images = [], []
    for cls in known_classes:
        cls_dir = data_root / "test" / cls
        if cls_dir.exists():
            known_images.extend([str(p) for p in cls_dir.glob("*.[jpJP][pnPN]*")])
    unknown_dir = data_root / "test" / unknown_class
    unknown_images = [str(p) for p in unknown_dir.glob("*.[jpJP][pnPN]*")] if unknown_dir.exists() else []
    known_feat = encode_images(model, preprocess, known_images, device)
    unknown_feat = encode_images(model, preprocess, unknown_images, device)
    if known_feat is None or unknown_feat is None:
        return {"auroc": float("nan")}
    scores_known, _ = osr_inference(known_feat.to(device), text_features)
    scores_unknown, _ = osr_inference(unknown_feat.to(device), text_features)
    return compute_osr_metrics(scores_known, scores_unknown)


print(f"\n=== G1 Batch Runner [{time.strftime('%Y-%m-%d %H:%M:%S')}] ===")

ckpt = load_checkpoint()
completed = set(ckpt["completed"])
remaining = [l for l in LOCO_TARGETS if l not in completed]
print(f"Completed: {ckpt['completed']}")
print(f"Remaining: {remaining}")

if not remaining:
    print("All done! Merging...")
    with open(RESULTS_FILE, "r", encoding="utf-8") as f:
        baseline = json.load(f)
    for loco in LOCO_TARGETS:
        key = f"G1_coarse__LOCO_{loco}"
        baseline["all_results"][key] = ckpt["results"][loco]
    prompts = ["G1_coarse", "G2_medium", "G3_fine"]
    summary = {}
    for p in prompts:
        vals = []
        for key, v in baseline["all_results"].items():
            if key.startswith(p) and not v.get("_skipped"):
                vals.append(v["auroc"])
        if vals:
            summary[p] = {"mean_auroc": float(np.mean(vals)), "std_auroc": float(np.std(vals)), "n": len(vals)}
    baseline["summary"] = summary
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(baseline, f, ensure_ascii=False, indent=2)
    print(f"Saved {RESULTS_FILE}")
    CHECKPOINT_FILE.unlink()
    sys.exit(0)

# Load CLIP once
print(f"Loading CLIP {CLIP_MODEL}...")
model, preprocess = clip_load(CLIP_MODEL, device=device)

for loco in remaining:
    known = [c for c in KNOWN_CLASSES if c != loco]
    print(f"\n>>> G1 × {loco} <<<")

    aurocs, all_m = [], {"aupr": [], "fpr_at_tpr95": [], "osrc_at_05": [], "osrc_at_10": []}
    for rep in range(NUM_REPEATS):
        metrics = eval_loco(model, preprocess, known, loco, PROMPTS_G1, RANDOM_SEED + rep)
        aurocs.append(metrics["auroc"])
        for k in all_m:
            all_m[k].append(metrics[k])
        print(f"  R{rep+1}: AUROC={metrics['auroc']:.4f} AUPR={metrics['aupr']:.4f} "
              f"FPR@95={metrics['fpr_at_tpr95']:.4f} OSCR@05={metrics['osrc_at_05']:.4f}")

    result = {
        "auroc": float(np.mean(aurocs)), "auroc_std": float(np.std(aurocs)),
        "aupr": float(np.mean(all_m["aupr"])), "aupr_std": float(np.std(all_m["aupr"])),
        "fpr_at_tpr95": float(np.mean(all_m["fpr_at_tpr95"])), "fpr_at_tpr95_std": float(np.std(all_m["fpr_at_tpr95"])),
        "osrc_at_05": float(np.mean(all_m["osrc_at_05"])), "osrc_at_05_std": float(np.std(all_m["osrc_at_05"])),
        "osrc_at_10": float(np.mean(all_m["osrc_at_10"])), "osrc_at_10_std": float(np.std(all_m["osrc_at_10"])),
    }
    ckpt["results"][loco] = result
    completed.add(loco)
    ckpt["completed"] = list(completed)
    save_checkpoint(ckpt)
    gc.collect()
    print(f"  -> {loco} done ({len(completed)}/{len(LOCO_TARGETS)})")

# All done — merge
print(f"\nAll LOCOs done! Merging into {RESULTS_FILE}...")
with open(RESULTS_FILE, "r", encoding="utf-8") as f:
    baseline = json.load(f)
for loco in LOCO_TARGETS:
    key = f"G1_coarse__LOCO_{loco}"
    baseline["all_results"][key] = ckpt["results"][loco]
    print(f"  {key}: AUROC={ckpt['results'][loco]['auroc']:.4f}")

prompts = ["G1_coarse", "G2_medium", "G3_fine"]
summary = {}
for p in prompts:
    vals = []
    for key, v in baseline["all_results"].items():
        if key.startswith(p) and not v.get("_skipped"):
            vals.append(v["auroc"])
    if vals:
        summary[p] = {"mean_auroc": float(np.mean(vals)), "std_auroc": float(np.std(vals)), "n": len(vals)}
baseline["summary"] = summary

with open(RESULTS_FILE, "w", encoding="utf-8") as f:
    json.dump(baseline, f, ensure_ascii=False, indent=2)

if CHECKPOINT_FILE.exists():
    CHECKPOINT_FILE.unlink()

del model, preprocess
gc.collect()
print(f"Done! {SUMMARY_FILE if False else RESULTS_FILE} updated.")
print(f"{'='*60}\n")
