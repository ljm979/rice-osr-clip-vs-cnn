# -*- coding: utf-8 -*-
"""Multi-repeat FULL five-metric OSR evaluation for the two winning configs,
with paired significance testing across the six LOCOs.

    CNN  : ResNet-50 + Feature Prototype
    CLIP : ViT-B/32 fine-tuned (last 3 blocks) + G2 prompt

WHY THIS EXISTS
---------------
The main repeat experiments (`cnn_results_repeats.json`,
`finetune_results_repeats.json`) saved only AUROC per seed, and
`complete_metrics.json` has all five metrics but only ONE run per LOCO.
Neither supports significance testing on AUPR / FPR@TPR95 / OSRC.
This script closes that gap: it retrains both configs for N seeds and records
the full five-metric vector per seed, then runs the same paired tests used in
`significance_analysis.py` (Wilcoxon signed-rank / paired t / sign test across
the 6 LOCO means) for EVERY metric.

COST
----
2 configs x 6 LOCOs x N seeds x 5 epochs on CPU.
At N=5 that is 60 training runs ~ 60-75 h CPU. Use --repeats / --configs /
--locos to scope it, and rely on checkpoint/resume to run in chunks. The
AUROC significance question is ALREADY answered (see significance_analysis.py,
no new compute); this run only adds error bars for the other four metrics.

USAGE
-----
    python significance_eval.py                 # all: 2 configs, 6 LOCOs, 5 seeds
    python significance_eval.py --repeats 5 --configs cnn clip
    python significance_eval.py --locos Tungro Healthy   # just the reversers
    python significance_eval.py --analyze-only  # skip training, just re-run tests
                                                # on whatever is in the checkpoint

Resume is automatic: completed (config, LOCO, seed) cells are skipped.
"""
import argparse
import gc
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, datasets, models
from PIL import Image

from config import *  # DATA_DIR, OUTPUT_DIR, PROMPTS_G2, FINETUNE_LAYERS, ...
from osr_metrics import compute_osr_metrics
from clip_adapter import load as clip_load, tokenize as clip_tokenize

# ── Constants (kept identical to complete_metrics.py for comparability) ─────
DEVICE = "cpu"
EPOCHS = 5
BATCH_CNN = 8
BATCH_CLIP = 16
LR = 1e-5
DEFAULT_SEEDS = [42, 142, 242, 342, 442]   # matches the 5-repeat BB/Tungro convention
METRIC_KEYS = ["auroc", "aupr", "fpr_at_tpr95", "osrc_at_05", "osrc_at_10"]
LOWER_BETTER = {"fpr_at_tpr95"}  # every other metric is higher-is-better

torch.set_num_threads(4)
torch.set_num_interop_threads(2)

ORGANIZED_DIR = DATA_DIR / "organized"
CKPT_FILE = OUTPUT_DIR / "significance_5metric_checkpoint.json"
OUT_FILE = OUTPUT_DIR / "significance_5metric_repeats.json"
LOG_FILE = Path(__file__).parent / "significance_eval.log"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
transform_cnn = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

_log_fh = open(LOG_FILE, "a", encoding="utf-8", buffering=1)


def log(*a):
    msg = " ".join(str(x) for x in a)
    _log_fh.write(msg + "\n"); _log_fh.flush()
    print(msg, flush=True)


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


# ── Checkpoint I/O ──────────────────────────────────────────────────────────
def load_ckpt():
    if CKPT_FILE.exists():
        return json.loads(CKPT_FILE.read_text(encoding="utf-8"))
    return {}


def save_ckpt(c):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_FILE.write_text(json.dumps(c, ensure_ascii=False, indent=2), encoding="utf-8")


def get_all_classes():
    return sorted([d.name for d in (ORGANIZED_DIR / "train").iterdir() if d.is_dir()])


# ══════════════════════════════════════════════════════════════════════════
# CNN: ResNet-50 + Feature Prototype  (scoring copied verbatim from complete_metrics.py)
# ══════════════════════════════════════════════════════════════════════════
def make_cnn_loaders(known_classes):
    train_ds = datasets.ImageFolder(ORGANIZED_DIR / "train", transform=transform_cnn)
    test_ds = datasets.ImageFolder(ORGANIZED_DIR / "test", transform=transform_cnn)
    label_map = {orig: i for i, orig in enumerate(known_classes)}
    train_ds.samples = [(p, label_map[s]) for p, s in train_ds.samples if s in known_classes]
    train_ds.targets = [label_map[s] for s in train_ds.targets if s in known_classes]
    train_loader = DataLoader(train_ds, batch_size=BATCH_CNN, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_CNN, shuffle=False, num_workers=0)
    return train_loader, test_loader


def build_cnn(n_classes):
    m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    m.fc = nn.Linear(m.fc.in_features, n_classes)
    return m.to(DEVICE)


@torch.no_grad()
def extract_features_cnn(model, loader):
    model.eval()
    feats, labs = [], []
    for x, y in loader:
        x = x.to(DEVICE)
        out = model.avgpool(model.layer4(model.layer3(model.layer2(
            model.layer1(model.maxpool(model.relu(model.bn1(model.conv1(x)))))))))
        feats.append(out.squeeze(-1).squeeze(-1).cpu().numpy())
        labs.append(y.numpy())
    if not feats:
        return None, None
    return np.concatenate(feats), np.concatenate(labs)


def evaluate_cnn_osr(model, train_loader, test_loader, known_classes, unknown_idx):
    nan = {k: float("nan") for k in METRIC_KEYS}
    train_feat, train_labels = extract_features_cnn(model, train_loader)
    test_feat, test_labels = extract_features_cnn(model, test_loader)
    if train_feat is None or test_feat is None:
        return nan
    proto = {}
    for c in range(len(known_classes)):
        mask = train_labels == c
        if mask.sum() > 0:
            p = train_feat[mask].mean(axis=0)
            proto[c] = p / (np.linalg.norm(p) + 1e-8)
    test_norm = test_feat / (np.linalg.norm(test_feat, axis=1, keepdims=True) + 1e-8)
    scores_all = np.max(np.stack([np.dot(test_norm, p) for p in proto.values()], axis=1), axis=1)
    sk = scores_all[np.isin(test_labels, known_classes)]
    su = scores_all[test_labels == unknown_idx]
    if len(sk) == 0 or len(su) == 0:
        return nan
    return compute_osr_metrics(sk, su)


def run_cnn(all_classes, unknown_class, unknown_idx, known_classes, seed):
    set_seed(seed)
    train_loader, test_loader = make_cnn_loaders(known_classes)
    model = build_cnn(len(known_classes))
    opt = AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    crit = nn.CrossEntropyLoss()
    epoch_results = []
    for ep in range(1, EPOCHS + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
        m = evaluate_cnn_osr(model, train_loader, test_loader, known_classes, unknown_idx)
        epoch_results.append({"epoch": ep, **{k: round(float(m[k]), 6) for k in METRIC_KEYS}})
        log(f"    CNN {unknown_class} seed{seed} E{ep}: "
            + " ".join(f"{k}={m[k]:.4f}" for k in METRIC_KEYS))
    del model
    gc.collect()
    return epoch_results


# ══════════════════════════════════════════════════════════════════════════
# CLIP: ViT-B/32 fine-tuned + G2  (scoring copied verbatim from complete_metrics.py)
# ══════════════════════════════════════════════════════════════════════════
class RiceDataset(Dataset):
    def __init__(self, paths, labels, preprocess):
        self.paths, self.labels, self.preprocess = paths, labels, preprocess

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        return self.preprocess(Image.open(self.paths[idx]).convert("RGB")), self.labels[idx]


def load_clip_train_val(known_names, preprocess):
    loaders = {}
    for split in ["train", "val"]:
        imgs, labs = [], []
        for ci, cn in enumerate(known_names):
            d = ORGANIZED_DIR / split / cn
            if d.exists():
                for p in d.glob("*.[jpJP][pnPN]*"):
                    imgs.append(str(p)); labs.append(ci)
        loaders[split] = DataLoader(RiceDataset(imgs, labs, preprocess),
                                    batch_size=BATCH_CLIP, shuffle=(split == "train"),
                                    num_workers=0)
    return loaders


@torch.no_grad()
def encode_images_clip(model, preprocess, paths, bs=64):
    out = []
    for i in range(0, len(paths), bs):
        imgs = []
        for p in paths[i:i + bs]:
            try:
                imgs.append(preprocess(Image.open(p).convert("RGB")))
            except Exception:
                continue
        if not imgs:
            continue
        f = model.encode_image(torch.stack(imgs).to(DEVICE))
        f = f / f.norm(dim=-1, keepdim=True)
        out.append(f.cpu().numpy())
    return np.concatenate(out, axis=0) if out else None


@torch.no_grad()
def evaluate_clip_osr(model, preprocess, text_features, known_names, unknown_class):
    nan = {k: float("nan") for k in METRIC_KEYS}
    known_imgs = []
    for cn in known_names:
        d = ORGANIZED_DIR / "test" / cn
        if d.exists():
            known_imgs.extend(str(p) for p in d.glob("*.[jpJP][pnPN]*"))
    ud = ORGANIZED_DIR / "test" / unknown_class
    unknown_imgs = [str(p) for p in ud.glob("*.[jpJP][pnPN]*")] if ud.exists() else []
    kf = encode_images_clip(model, preprocess, known_imgs)
    uf = encode_images_clip(model, preprocess, unknown_imgs)
    if kf is None or uf is None:
        return nan
    tf = text_features.cpu().numpy()

    def softmax(x):
        e = np.exp(x - np.max(x, axis=1, keepdims=True))
        return e / np.sum(e, axis=1, keepdims=True)

    ks = np.max(softmax(kf @ tf.T), axis=1)
    us = np.max(softmax(uf @ tf.T), axis=1)
    return compute_osr_metrics(ks, us)


def run_clip(all_classes, unknown_class, unknown_idx, known_classes, seed):
    set_seed(seed)
    known_names = [all_classes[i] for i in known_classes]
    import clip_adapter
    clip_adapter._CACHED.clear()          # fresh weights per run — no cross-task leak
    model, preprocess = clip_load("ViT-B/32", device=DEVICE)
    loaders = load_clip_train_val(known_names, preprocess)
    train_loader, val_loader = loaders["train"], loaders["val"]

    text_tokens = clip_tokenize([PROMPTS_G2[c] for c in known_names]).to(DEVICE)
    with torch.no_grad():
        text_features = model.encode_text(text_tokens)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    for p in model.parameters():
        p.requires_grad = False
    blocks = model.visual.transformer.resblocks
    for i in range(len(blocks) - FINETUNE_LAYERS, len(blocks)):
        for p in blocks[i].parameters():
            p.requires_grad = True
    opt = AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)
    crit = nn.CrossEntropyLoss()

    epoch_results = []
    for ep in range(1, EPOCHS + 1):
        model.train()
        for imgs, labs in train_loader:
            imgs, labs = imgs.to(DEVICE), labs.to(DEVICE)
            opt.zero_grad()
            f = model.encode_image(imgs)
            f = f / f.norm(dim=-1, keepdim=True)
            loss = crit(f @ text_features.T, labs)
            loss.backward()
            opt.step()
        model.eval()
        m = evaluate_clip_osr(model, preprocess, text_features, known_names, unknown_class)
        epoch_results.append({"epoch": ep, **{k: round(float(m[k]), 6) for k in METRIC_KEYS}})
        log(f"    CLIP {unknown_class} seed{seed} E{ep}: "
            + " ".join(f"{k}={m[k]:.4f}" for k in METRIC_KEYS))
    del model
    gc.collect()
    return epoch_results


# ══════════════════════════════════════════════════════════════════════════
# Best-epoch selection (by AUROC) + repeat aggregation
# ══════════════════════════════════════════════════════════════════════════
def best_by_auroc(epoch_results):
    aurocs = [r["auroc"] for r in epoch_results]
    bi = int(np.nanargmax(aurocs))
    best = epoch_results[bi]
    return {"best_epoch": bi + 1, **{f"best_{k}": best[k] for k in METRIC_KEYS}}


def run_cell(config, all_classes, unknown_class, unknown_idx, known_classes, seed, ckpt):
    key = f"{config}__LOCO_{unknown_class}__seed{seed}"
    if key in ckpt:
        return
    log(f"\n[{config.upper()}] LOCO_{unknown_class} seed={seed}")
    t0 = time.time()
    runner = run_cnn if config == "cnn" else run_clip
    epoch_results = runner(all_classes, unknown_class, unknown_idx, known_classes, seed)
    ckpt[key] = {
        "config": config, "unknown_class": unknown_class, "seed": seed,
        "elapsed_seconds": int(time.time() - t0),
        **best_by_auroc(epoch_results),
        "epoch_results": epoch_results,
    }
    save_ckpt(ckpt)
    log(f"  [OK] {key} best E{ckpt[key]['best_epoch']} "
        f"AUROC={ckpt[key]['best_auroc']:.4f} ({ckpt[key]['elapsed_seconds']}s)")


# ══════════════════════════════════════════════════════════════════════════
# Significance tests (paired across the 6 LOCO means, for every metric)
# ══════════════════════════════════════════════════════════════════════════
def _paired_tests(cnn_means, clip_means, lower_better):
    """Return dict of test results. 'CNN better' respects metric direction."""
    try:
        from scipy import stats as sp
    except Exception:
        sp = None
    diffs = [c - g for c, g in zip(cnn_means, clip_means)]
    if lower_better:
        cnn_wins = sum(1 for d in diffs if d < 0)
        clip_wins = sum(1 for d in diffs if d > 0)
    else:
        cnn_wins = sum(1 for d in diffs if d > 0)
        clip_wins = sum(1 for d in diffs if d < 0)
    res = {
        "cnn_grand_mean": float(np.mean(cnn_means)),
        "clip_grand_mean": float(np.mean(clip_means)),
        "mean_delta_cnn_minus_clip": float(np.mean(diffs)),
        "cnn_wins": cnn_wins, "clip_wins": clip_wins,
        "lower_is_better": lower_better,
    }
    nz = [d for d in diffs if d != 0]
    if sp is not None and len(nz) > 0:
        try:
            w = sp.wilcoxon(nz)
            res["wilcoxon_W"], res["wilcoxon_p"] = float(w.statistic), float(w.pvalue)
        except Exception as e:
            res["wilcoxon_p"] = f"n/a ({e})"
        t = sp.ttest_rel(cnn_means, clip_means)
        res["paired_t"], res["paired_t_p"] = float(t.statistic), float(t.pvalue)
        k = min(cnn_wins, clip_wins)
        res["sign_test_p"] = float(sp.binomtest(k, cnn_wins + clip_wins, 0.5).pvalue) \
            if (cnn_wins + clip_wins) > 0 else 1.0
    else:
        res["note"] = "scipy unavailable; only descriptive stats computed"
    return res


def aggregate_and_test(ckpt, all_classes):
    """Build per-(config,LOCO) mean vectors and run paired tests per metric."""
    def cell_bests(config, cls):
        vals = {k: [] for k in METRIC_KEYS}
        for key, v in ckpt.items():
            if v.get("config") == config and v.get("unknown_class") == cls:
                for k in METRIC_KEYS:
                    vals[k].append(v[f"best_{k}"])
        return vals

    per_loco = {}
    for cls in all_classes:
        per_loco[cls] = {
            "cnn": cell_bests("cnn", cls),
            "clip": cell_bests("clip", cls),
        }

    # only keep LOCOs where BOTH configs have >=1 seed
    usable = [c for c in all_classes
              if per_loco[c]["cnn"]["auroc"] and per_loco[c]["clip"]["auroc"]]

    summary = {"n_locos": len(usable), "locos": usable, "per_metric": {}}
    for metric in METRIC_KEYS:
        cnn_means = [float(np.mean(per_loco[c]["cnn"][metric])) for c in usable]
        clip_means = [float(np.mean(per_loco[c]["clip"][metric])) for c in usable]
        summary["per_metric"][metric] = _paired_tests(
            cnn_means, clip_means, metric in LOWER_BETTER)

    # attach per-LOCO mean/std table
    table = {}
    for c in usable:
        table[c] = {}
        for cfg in ("cnn", "clip"):
            table[c][cfg] = {
                k: {"mean": float(np.mean(per_loco[c][cfg][k])),
                    "std": float(np.std(per_loco[c][cfg][k], ddof=1))
                    if len(per_loco[c][cfg][k]) > 1 else 0.0,
                    "n": len(per_loco[c][cfg][k])}
                for k in METRIC_KEYS
            }
    return summary, table


def print_report(summary, table):
    log("\n" + "=" * 78)
    log(f"FIVE-METRIC SIGNIFICANCE  (paired across {summary['n_locos']} LOCOs, "
        f"CNN R50+Proto vs CLIP-G2)")
    log("=" * 78)
    for metric in METRIC_KEYS:
        r = summary["per_metric"][metric]
        arrow = "lower=better" if r["lower_is_better"] else "higher=better"
        wp = r.get("wilcoxon_p", "n/a")
        wp = f"{wp:.3f}" if isinstance(wp, float) else wp
        tp = r.get("paired_t_p", float("nan"))
        sp_ = r.get("sign_test_p", float("nan"))
        log(f"{metric:<14}({arrow:>12})  "
            f"CNN {r['cnn_grand_mean']:.3f} vs CLIP {r['clip_grand_mean']:.3f}  "
            f"CNN wins {r['cnn_wins']}/{r['cnn_wins']+r['clip_wins']}  "
            f"Wilcoxon p={wp}  t p={tp:.3f}  sign p={sp_:.3f}")
    log("-" * 78)
    log("Per-LOCO AUROC mean+/-std (n seeds):")
    for c, d in table.items():
        cn, cl = d["cnn"]["auroc"], d["clip"]["auroc"]
        log(f"  {c:<18} CNN {cn['mean']:.3f}+/-{cn['std']:.3f}(n={cn['n']})   "
            f"CLIP {cl['mean']:.3f}+/-{cl['std']:.3f}(n={cl['n']})")
    log("=" * 78)


# ══════════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=len(DEFAULT_SEEDS),
                    help="number of seeds (default 5)")
    ap.add_argument("--configs", nargs="+", default=["cnn", "clip"],
                    choices=["cnn", "clip"])
    ap.add_argument("--locos", nargs="+", default=None,
                    help="subset of unknown classes (default: all 6)")
    ap.add_argument("--analyze-only", action="store_true",
                    help="skip training; re-run tests on the existing checkpoint")
    args = ap.parse_args()

    all_classes = get_all_classes()
    seeds = DEFAULT_SEEDS[:args.repeats] if args.repeats <= len(DEFAULT_SEEDS) \
        else DEFAULT_SEEDS + [542 + 100 * i for i in range(args.repeats - len(DEFAULT_SEEDS))]
    locos = args.locos or all_classes

    ckpt = load_ckpt()

    if not args.analyze_only:
        total = len(args.configs) * len(locos) * len(seeds)
        log("=" * 78)
        log(f"SIGNIFICANCE EVAL  configs={args.configs} locos={locos} seeds={seeds}")
        log(f"Total cells: {total} (done so far: "
            f"{sum(1 for k in ckpt if any(k.startswith(cf) for cf in args.configs))})")
        log("=" * 78)
        for cls in locos:
            unknown_idx = all_classes.index(cls)
            known = [i for i in range(len(all_classes)) if i != unknown_idx]
            for config in args.configs:
                for seed in seeds:
                    try:
                        run_cell(config, all_classes, cls, unknown_idx, known, seed, ckpt)
                    except Exception as e:
                        log(f"  ERROR {config}/{cls}/seed{seed}: {e}")
                        import traceback
                        traceback.print_exc(file=_log_fh)

    # Final aggregate + significance (works on whatever cells exist)
    summary, table = aggregate_and_test(ckpt, all_classes)
    OUT_FILE.write_text(json.dumps(
        {"per_seed": ckpt, "significance": summary, "per_loco_table": table},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print_report(summary, table)
    log(f"\nWrote {OUT_FILE}")
    if CKPT_FILE.exists() and not args.analyze_only:
        # keep checkpoint until a full run is confirmed complete by the user
        log(f"(checkpoint retained at {CKPT_FILE.name} for resume)")


if __name__ == "__main__":
    main()
