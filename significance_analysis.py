# -*- coding: utf-8 -*-
"""Significance analysis of the CNN-vs-CLIP head-to-head on AUROC repeats.

Reads the existing multi-seed AUROC repeats (no new experiments needed):
  - output/cnn_results_repeats.json       (CNN, 3 seeds/LOCO)
  - output/finetune_results_repeats.json  (CLIP, 3 seeds; 5 for BB & Tungro)

Primary comparison (matches the paper's reported configs):
  CNN  = ResNet50 + Feature_Prototype   (best overall CNN)
  CLIP = G2_medium                       (the prompt CLIP is fine-tuned on)

Tests
-----
1. Aggregate (Demsar 2006 protocol for comparing two classifiers across
   multiple datasets): pair the 6 LOCO means and run
   - Wilcoxon signed-rank (exact, n=6)
   - paired t-test
   - two-sided sign test (binomial)
2. Per-LOCO seed-level: Mann-Whitney U on the raw seed AUROCs, with
   Holm-Bonferroni correction across the 6 LOCOs.
3. Sensitivity: repeat the aggregate test using the *best CLIP prompt per
   LOCO* instead of fixing G2, to show the conclusion is not an artefact of
   the prompt choice.

Writes output/significance_analysis.json and prints a report.
scipy is used when available; otherwise exact fallbacks are used for the
small-n tests (Wilcoxon, sign) and a normal approx for Mann-Whitney.
"""
import json
import math
from itertools import combinations
from pathlib import Path

OUT = Path(__file__).parent / "output"
CNN_JSON = OUT / "cnn_results_repeats.json"
CLIP_JSON = OUT / "finetune_results_repeats.json"

CNN_BEST = "ResNet50__Feature_Prototype"
CLIP_REPORTED = "G2_medium"
CLIP_PROMPTS = ["G1_coarse", "G2_medium", "G3_fine"]

LOCO_ORDER = [
    "Brown_Spot", "Leaf_Blast", "Neck_Blast",
    "Bacterial_Blight", "Tungro", "Healthy",
]

# ── optional scipy ─────────────────────────────────────────────────────────
try:
    from scipy import stats as _sp
    HAVE_SCIPY = True
except Exception:
    _sp = None
    HAVE_SCIPY = False


# ── small-n exact fallbacks (used only if scipy missing) ───────────────────
def _mean(xs):
    return sum(xs) / len(xs)


def _std(xs, ddof=1):
    if len(xs) <= ddof:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - ddof))


def wilcoxon_signed_rank_exact(diffs):
    """Two-sided exact Wilcoxon signed-rank. Returns (W, p). Zeros dropped."""
    d = [x for x in diffs if x != 0]
    n = len(d)
    if n == 0:
        return float("nan"), 1.0
    order = sorted(range(n), key=lambda i: abs(d[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(d[order[j + 1]]) == abs(d[order[i]]):
            j += 1
        avg = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    w_plus = sum(ranks[i] for i in range(n) if d[i] > 0)
    # exact null: enumerate all 2^n sign assignments of the rank magnitudes
    mags = ranks
    total = 1 << n
    ge = 0
    target = w_plus
    for mask in range(total):
        s = sum(mags[i] for i in range(n) if (mask >> i) & 1)
        if s >= target:
            ge += 1
    p_upper = ge / total
    # symmetric two-sided
    p = min(1.0, 2.0 * min(p_upper, 1.0 - p_upper + ge / total))
    # simpler robust two-sided via min tail:
    le = sum(
        1 for mask in range(total)
        if sum(mags[i] for i in range(n) if (mask >> i) & 1) <= target
    )
    p = min(1.0, 2.0 * min(ge, le) / total)
    return w_plus, p


def sign_test_two_sided(wins, losses):
    """Exact two-sided binomial sign test at p=0.5 (ties excluded)."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def paired_t(diffs):
    n = len(diffs)
    m = _mean(diffs)
    s = _std(diffs, ddof=1)
    if s == 0:
        return float("inf") if m != 0 else 0.0, 0.0 if m != 0 else 1.0
    se = s / math.sqrt(n)
    t = m / se
    # two-sided p via t distribution — use scipy if available else normal approx
    if HAVE_SCIPY:
        p = 2 * _sp.t.sf(abs(t), df=n - 1)
    else:
        p = 2 * (1 - 0.5 * (1 + math.erf(abs(t) / math.sqrt(2))))
    return t, p


def mann_whitney(a, b):
    """Two-sided Mann-Whitney U. scipy if available, else normal approx."""
    if HAVE_SCIPY:
        u, p = _sp.mannwhitneyu(a, b, alternative="two-sided")
        return float(u), float(p)
    # normal approximation with tie correction
    na, nb = len(a), len(b)
    combined = sorted([(v, 0) for v in a] + [(v, 1) for v in b])
    ranks = [0.0] * (na + nb)
    i = 0
    while i < len(combined):
        j = i
        while j + 1 < len(combined) and combined[j + 1][0] == combined[i][0]:
            j += 1
        avg = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            ranks[k] = avg
        i = j + 1
    r_a = sum(ranks[k] for k in range(na + nb) if combined[k][1] == 0)
    u_a = r_a - na * (na + 1) / 2.0
    mu = na * nb / 2.0
    sigma = math.sqrt(na * nb * (na + nb + 1) / 12.0)
    if sigma == 0:
        return u_a, 1.0
    z = (u_a - mu) / sigma
    p = 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))
    return u_a, min(1.0, p)


def holm_bonferroni(pvals):
    """Return Holm-adjusted p-values preserving input order."""
    idx = sorted(range(len(pvals)), key=lambda i: pvals[i])
    m = len(pvals)
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(idx):
        val = (m - rank) * pvals[i]
        running = max(running, val)
        adj[i] = min(1.0, running)
    return adj


def wilcoxon(diffs):
    if HAVE_SCIPY:
        d = [x for x in diffs if x != 0]
        try:
            res = _sp.wilcoxon(d, alternative="two-sided", mode="exact")
        except TypeError:  # older scipy uses method=
            res = _sp.wilcoxon(d, alternative="two-sided", method="exact")
        return float(res.statistic), float(res.pvalue)
    return wilcoxon_signed_rank_exact(diffs)


# ── load ───────────────────────────────────────────────────────────────────
cnn = json.loads(CNN_JSON.read_text(encoding="utf-8"))
clip = json.loads(CLIP_JSON.read_text(encoding="utf-8"))


def cnn_seeds(loco):
    return cnn[f"LOCO_{loco}"][CNN_BEST]["best_aurocs"]


def clip_seeds(loco, prompt):
    return clip[f"LOCO_{loco}"][prompt]["best_aurocs"]


# ── per-LOCO table + seed-level tests ──────────────────────────────────────
per_loco = []
per_loco_p = []
for loco in LOCO_ORDER:
    c = cnn_seeds(loco)
    g = clip_seeds(loco, CLIP_REPORTED)
    cm, gm = _mean(c), _mean(g)
    u, p = mann_whitney(c, g)
    per_loco.append({
        "loco": loco,
        "cnn_mean": cm, "cnn_std": _std(c), "cnn_n": len(c),
        "clip_g2_mean": gm, "clip_g2_std": _std(g), "clip_g2_n": len(g),
        "delta_cnn_minus_clip": cm - gm,
        "winner": "CNN" if cm > gm else "CLIP",
        "mannwhitney_u": u, "mannwhitney_p": p,
    })
    per_loco_p.append(p)

holm = holm_bonferroni(per_loco_p)
for row, h in zip(per_loco, holm):
    row["mannwhitney_p_holm"] = h

# ── aggregate paired tests on the 6 LOCO means (primary: CLIP fixed at G2) ──
cnn_means = [r["cnn_mean"] for r in per_loco]
clip_means = [r["clip_g2_mean"] for r in per_loco]
diffs = [a - b for a, b in zip(cnn_means, clip_means)]
wins = sum(1 for d in diffs if d > 0)
losses = sum(1 for d in diffs if d < 0)

W, pw = wilcoxon(diffs)
t, pt = paired_t(diffs)
ps = sign_test_two_sided(wins, losses)

aggregate_g2 = {
    "clip_config": "G2_medium (fixed)",
    "cnn_grand_mean": _mean(cnn_means),
    "clip_grand_mean": _mean(clip_means),
    "mean_delta_cnn_minus_clip": _mean(diffs),
    "cnn_wins": wins, "clip_wins": losses,
    "wilcoxon_W": W, "wilcoxon_p": pw,
    "paired_t": t, "paired_t_p": pt,
    "sign_test_p": ps,
}

# ── sensitivity: best CLIP prompt per LOCO ─────────────────────────────────
clip_best_means = []
clip_best_prompt = []
for loco in LOCO_ORDER:
    best_p, best_m = None, -1.0
    for pr in CLIP_PROMPTS:
        m = _mean(clip_seeds(loco, pr))
        if m > best_m:
            best_m, best_p = m, pr
    clip_best_means.append(best_m)
    clip_best_prompt.append(best_p)

diffs_b = [a - b for a, b in zip(cnn_means, clip_best_means)]
wins_b = sum(1 for d in diffs_b if d > 0)
losses_b = sum(1 for d in diffs_b if d < 0)
Wb, pwb = wilcoxon(diffs_b)
tb, ptb = paired_t(diffs_b)
psb = sign_test_two_sided(wins_b, losses_b)

aggregate_best = {
    "clip_config": "best prompt per LOCO",
    "clip_best_prompt_per_loco": dict(zip(LOCO_ORDER, clip_best_prompt)),
    "cnn_grand_mean": _mean(cnn_means),
    "clip_grand_mean": _mean(clip_best_means),
    "mean_delta_cnn_minus_clip": _mean(diffs_b),
    "cnn_wins": wins_b, "clip_wins": losses_b,
    "wilcoxon_W": Wb, "wilcoxon_p": pwb,
    "paired_t": tb, "paired_t_p": ptb,
    "sign_test_p": psb,
}

result = {
    "meta": {
        "cnn_config": CNN_BEST,
        "clip_reported": CLIP_REPORTED,
        "scipy_available": HAVE_SCIPY,
        "note": "AUROC only; seeds = 42/142/242 (CNN, CLIP) + 342/442 (CLIP BB & Tungro).",
    },
    "per_loco": per_loco,
    "aggregate_clip_g2": aggregate_g2,
    "aggregate_clip_best_prompt": aggregate_best,
}

(OUT / "significance_analysis.json").write_text(
    json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


# ── report ─────────────────────────────────────────────────────────────────
def f(x, n=3):
    return f"{x:.{n}f}"

print("=" * 74)
print(f"Significance analysis  (scipy={'yes' if HAVE_SCIPY else 'no, fallbacks'})")
print(f"CNN = {CNN_BEST}   vs   CLIP = {CLIP_REPORTED}")
print("=" * 74)
print(f"{'LOCO':<18}{'CNN mean±sd':<18}{'CLIP mean±sd':<18}{'Δ':>8}  {'win':<5}{'MW p':>8}{'Holm':>8}")
for r in per_loco:
    print(f"{r['loco']:<18}"
          f"{f(r['cnn_mean'])}±{f(r['cnn_std'],3)}   "
          f"{f(r['clip_g2_mean'])}±{f(r['clip_g2_std'],3)}   "
          f"{r['delta_cnn_minus_clip']:+.3f}  {r['winner']:<5}"
          f"{r['mannwhitney_p']:>8.3f}{r['mannwhitney_p_holm']:>8.3f}")

print("-" * 74)
a = aggregate_g2
print("AGGREGATE (CLIP fixed at G2, 6 paired LOCO means):")
print(f"  CNN grand mean {f(a['cnn_grand_mean'])}  vs  CLIP {f(a['clip_grand_mean'])}"
      f"   (Δ={a['mean_delta_cnn_minus_clip']:+.4f})")
print(f"  CNN wins {a['cnn_wins']}/6   CLIP wins {a['clip_wins']}/6")
print(f"  Wilcoxon signed-rank  W={f(a['wilcoxon_W'],1)}  p={f(a['wilcoxon_p'])}")
print(f"  Paired t-test         t={f(a['paired_t'],3)}  p={f(a['paired_t_p'])}")
print(f"  Sign test (2-sided)   p={f(a['sign_test_p'])}")

b = aggregate_best
print("-" * 74)
print("SENSITIVITY (CLIP = best prompt per LOCO):")
print(f"  best prompt/LOCO: {b['clip_best_prompt_per_loco']}")
print(f"  CNN grand mean {f(b['cnn_grand_mean'])}  vs  CLIP {f(b['clip_grand_mean'])}"
      f"   (Δ={b['mean_delta_cnn_minus_clip']:+.4f})")
print(f"  CNN wins {b['cnn_wins']}/6   CLIP wins {b['clip_wins']}/6")
print(f"  Wilcoxon  W={f(b['wilcoxon_W'],1)}  p={f(b['wilcoxon_p'])}"
      f"    paired t p={f(b['paired_t_p'])}    sign p={f(b['sign_test_p'])}")
print("=" * 74)
print(f"Wrote {OUT / 'significance_analysis.json'}")
