"""Statistical protocol (Section 5.7): mean +- SD over seeds, paired bootstrap 95% CI,
Wilcoxon signed-rank, Holm correction, paired Cohen's d (d_z), Friedman test with
Nemenyi post-hoc and a critical-difference diagram."""
from __future__ import annotations
import numpy as np
from scipy import stats as ss


def mean_sd(x):
    x = np.asarray(x, float); return float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else 0.0


def paired_bootstrap_ci(a, b, n_boot=10_000, alpha=0.05, seed=0):
    """CI of mean(a - b) over paired items (per-example scores, seeds pooled)."""
    a, b = np.asarray(a, float), np.asarray(b, float); d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return float(d.mean()), float(lo), float(hi), float((boots <= 0).mean())


def wilcoxon(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    if np.allclose(d, 0):
        return 0.0, 1.0
    r = ss.wilcoxon(d, zero_method="pratt", alternative="two-sided")
    return float(r.statistic), float(r.pvalue)


def cohens_dz(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    sd = d.std(ddof=1)
    return float(d.mean() / sd) if sd > 0 else float("inf") * np.sign(d.mean())


def holm(pvals):
    p = np.asarray(pvals, float); m = len(p); order = np.argsort(p)
    adj = np.empty(m); run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * p[i]); adj[i] = min(1.0, run)
    return adj


def friedman_nemenyi(scores, alpha=0.05):
    """scores: array (N datasets x k methods), higher = better.
    Returns chi2, p, average ranks (1 = best), critical difference."""
    S = np.asarray(scores, float); N, k = S.shape
    chi2, p = ss.friedmanchisquare(*[S[:, j] for j in range(k)])
    ranks = np.vstack([ss.rankdata(-row) for row in S]).mean(0)
    q = ss.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    cd = q * np.sqrt(k * (k + 1) / (6.0 * N))
    return float(chi2), float(p), ranks, float(cd)


def cd_diagram(names, ranks, cd, path, title=""):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = np.argsort(ranks); k = len(names)
    fig, ax = plt.subplots(figsize=(8, 0.35 * k + 1.4))
    ax.set_xlim(1, k); ax.set_ylim(0, k + 1); ax.invert_xaxis(); ax.get_yaxis().set_visible(False)
    for s in ("left", "right", "bottom"):
        ax.spines[s].set_visible(False)
    ax.xaxis.set_ticks_position("top")
    for i, j in enumerate(order):
        y = k - i
        ax.plot([ranks[j], ranks[j]], [k + 0.5, y], color="0.5", lw=0.8)
        ax.text(ranks[j], y, f" {names[j]} ({ranks[j]:.2f})", va="center",
                ha="right" if i < k / 2 else "left", fontsize=8)
    ax.plot([1, 1 + cd], [0.4, 0.4], color="k", lw=2); ax.text(1 + cd / 2, 0.1, f"CD = {cd:.2f}", ha="center", fontsize=8)
    # cliques of methods not significantly different
    srt = ranks[order]; yy = k + 0.8
    for a in range(k):
        b = a
        while b + 1 < k and srt[b + 1] - srt[a] <= cd:
            b += 1
        if b > a:
            ax.plot([srt[a], srt[b]], [yy, yy], color="k", lw=3); yy += 0.15
    ax.set_title(title, fontsize=9); fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)
