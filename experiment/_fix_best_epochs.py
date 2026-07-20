# -*- coding: utf-8 -*-
"""One-shot fix: sync best_epochs with best_aurocs for BB & Tungro (n=5).

R3/R4 best-epoch values were recovered from experiment_log.txt (lines 1422-1585,
the 'Extra Repeats: BB & Tungro R3,R4' run of 2026-06-26). Each recovered AUROC
matches positions 4-5 of the JSON best_aurocs arrays, confirming the R3/R4 order.
"""
import json, shutil, sys
from pathlib import Path

P = Path(__file__).parent / "output" / "finetune_results_repeats.json"

# (loco, prompt) -> [R3_best_epoch, R4_best_epoch] from the log
EXTRA = {
    "LOCO_Bacterial_Blight": {"G1_coarse": [3, 3], "G2_medium": [4, 2], "G3_fine": [5, 5]},
    "LOCO_Tungro":           {"G1_coarse": [2, 2], "G2_medium": [1, 3], "G3_fine": [1, 3]},
}
# Sanity anchors: expected R3/R4 AUROC (rounded) to re-verify mapping before writing
ANCHOR = {
    "LOCO_Bacterial_Blight": {"G1_coarse": [0.9227, 0.8867], "G2_medium": [0.9444, 0.9483], "G3_fine": [0.9208, 0.9057]},
    "LOCO_Tungro":           {"G1_coarse": [1.0000, 0.9998], "G2_medium": [1.0000, 1.0000], "G3_fine": [1.0000, 1.0000]},
}

data = json.loads(P.read_text(encoding="utf-8"))

# Verify + apply
for loco, prompts in EXTRA.items():
    for prompt, eps in prompts.items():
        e = data[loco][prompt]
        na, ne = len(e["best_aurocs"]), len(e["best_epochs"])
        if ne == 5:
            print(f"SKIP {loco}/{prompt}: best_epochs already length 5 (idempotent)")
            continue
        assert na == 5, f"{loco}/{prompt}: expected 5 best_aurocs, got {na}"
        assert ne == 3, f"{loco}/{prompt}: expected 3 best_epochs, got {ne}"
        # re-verify R3/R4 auroc anchors
        for i, exp in enumerate(ANCHOR[loco][prompt]):
            got = e["best_aurocs"][3 + i]
            assert abs(got - exp) < 1e-3, f"{loco}/{prompt} R{3+i}: auroc {got} != anchor {exp}"
        e["best_epochs"] = e["best_epochs"] + eps
        assert len(e["best_epochs"]) == 5

# Global consistency check across ALL entries
bad = []
for loco, pd in data.items():
    for prompt, e in pd.items():
        if len(e["best_aurocs"]) != len(e["best_epochs"]):
            bad.append(f"{loco}/{prompt}: aurocs={len(e['best_aurocs'])} epochs={len(e['best_epochs'])}")
if bad:
    print("STILL INCONSISTENT:", bad); sys.exit(1)
print("All entries consistent: best_aurocs length == best_epochs length")

# Backup original bytes, then write
bak = P.with_name(P.name + ".pre_epochfix.bak")
if not bak.exists():
    shutil.copy2(P, bak)
    print(f"Backup written: {bak.name}")
P.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
print("OK: finetune_results_repeats.json updated")

# Echo the fixed arrays
for loco in EXTRA:
    for prompt in EXTRA[loco]:
        e = data[loco][prompt]
        print(f"  {loco}/{prompt}: epochs={e['best_epochs']} aurocs_n={len(e['best_aurocs'])}")
