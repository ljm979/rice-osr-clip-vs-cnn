# -*- coding: utf-8 -*-
"""重跑 G1 baseline — 修复早期 v1 缺失的 AUPR/FPR/OSCR 指标"""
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

# 只跑非 Healthy 的 LOCO，仅 G1 prompt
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
    """单次 OSR 评估，返回完整指标"""
    np.random.seed(seed)
    text_tokens = clip_tokenize([prompt_dict[c] for c in known_classes]).to(device)
    text_features = model.encode_text(text_tokens)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    known_images = []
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


# ── Main ─────────────────────────────────────────────────────────────
print(f"\n=== G1 Rerun [{time.strftime('%Y-%m-%d %H:%M:%S')}] ===")

ckpt = load_checkpoint()
completed = set(ckpt["completed"])

# Find first uncompleted
target = None
for loco in LOCO_TARGETS:
    if loco not in completed:
        target = loco
        break

if target is None:
    print("All G1 LOCOs complete! Merging into baseline_results.json...")

    # Merge G1 results into baseline_results.json
    with open(RESULTS_FILE, "r", encoding="utf-8") as f:
        baseline = json.load(f)

    for loco in LOCO_TARGETS:
        key = f"G1_coarse__LOCO_{loco}"
        new_data = ckpt["results"][loco]
        baseline["all_results"][key] = new_data
        print(f"  Updated {key}: AUROC={new_data['auroc']:.4f}, AUPR={new_data['aupr']:.4f}, "
              f"FPR@95={new_data['fpr_at_tpr95']:.4f}, OSCR@05={new_data['osrc_at_05']:.4f}")

    # Recompute summary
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
    print(f"Updated {RESULTS_FILE}")

    if CHECKPOINT_FILE.exists():
        CHECKPOINT_FILE.unlink()
    sys.exit(0)

loco = target
known = [c for c in KNOWN_CLASSES if c != loco]
total = len(LOCO_TARGETS)
remaining = total - len(completed)
print(f"Progress: {len(completed)}/{total} done, {remaining} remaining")
print(f"\n>>> G1 × {loco} <<<")

# Load CLIP
print(f"Loading CLIP {CLIP_MODEL}...")
model, preprocess = clip_load(CLIP_MODEL, device=device)

# Run 5 repeats
aurocs = []
all_metrics = {k: [] for k in ["aupr", "fpr_at_tpr95", "osrc_at_05", "osrc_at_10"]}

for rep in range(NUM_REPEATS):
    seed = RANDOM_SEED + rep
    metrics = eval_loco(model, preprocess, known, loco, PROMPTS_G1, seed)
    aurocs.append(metrics["auroc"])
    for k in all_metrics:
        all_metrics[k].append(metrics[k])
    print(f"  Repeat {rep+1}: AUROC={metrics['auroc']:.4f}, AUPR={metrics['aupr']:.4f}, "
          f"FPR@95={metrics['fpr_at_tpr95']:.4f}, OSCR@05={metrics['osrc_at_05']:.4f}")

result = {
    "auroc": float(np.mean(aurocs)),
    "auroc_std": float(np.std(aurocs)),
    "aupr": float(np.mean(all_metrics["aupr"])),
    "aupr_std": float(np.std(all_metrics["aupr"])),
    "fpr_at_tpr95": float(np.mean(all_metrics["fpr_at_tpr95"])),
    "fpr_at_tpr95_std": float(np.std(all_metrics["fpr_at_tpr95"])),
    "osrc_at_05": float(np.mean(all_metrics["osrc_at_05"])),
    "osrc_at_05_std": float(np.std(all_metrics["osrc_at_05"])),
    "osrc_at_10": float(np.mean(all_metrics["osrc_at_10"])),
    "osrc_at_10_std": float(np.std(all_metrics["osrc_at_10"])),
}

ckpt["results"][loco] = result
completed.add(loco)
ckpt["completed"] = list(completed)
save_checkpoint(ckpt)

del model, preprocess
gc.collect()

print(f"\nDone. {len(completed)}/{total} G1 LOCOs complete. Run again for next.")
print(f"{'='*60}\n")
