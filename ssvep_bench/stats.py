"""Statistics across people.

The unit of replication is the subject. 240 trials from one person are 240 looks at the same brain, so every
test and interval here is computed on one number per subject.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats

MIN_SUBJECTS_FOR_TEST = 6  # with five pairs the smallest two-sided p a Wilcoxon test can give is 0.0625


def holm(pvals: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values. NaNs (tests that were not run) are left out of the count."""
    p = np.asarray(pvals, dtype=np.float64)
    out = np.full(p.shape, np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    if ok.size == 0:
        return out
    order = ok[np.argsort(p[ok], kind="stable")]
    stepped = p[order] * np.arange(ok.size, 0, -1)
    out[order] = np.minimum(np.maximum.accumulate(stepped), 1.0)
    return out


def bootstrap_ci(x: np.ndarray, n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Mean of `x` with a percentile bootstrap interval, resampling subjects: (mean, low, high)."""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return (np.nan, np.nan, np.nan)
    idx = np.random.default_rng(seed).integers(x.size, size=(n_boot, x.size))
    lo, hi = np.quantile(x[idx].mean(axis=1), [alpha / 2, 1 - alpha / 2])
    return float(x.mean()), float(lo), float(hi)


def rank_biserial(diff: np.ndarray) -> float:
    """Matched-pairs rank-biserial correlation: +1 if every subject improved, -1 if every subject got worse."""
    d = np.asarray(diff, dtype=np.float64)
    d = d[d != 0]
    if d.size == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(d))
    return float((ranks[d > 0].sum() - ranks[d < 0].sum()) / ranks.sum())


def wilcoxon_p(diff: np.ndarray) -> tuple[float, float]:
    """Two-sided signed-rank test of paired differences: (W, p).

    (NaN, NaN) with fewer than six subjects. If nobody changed at all there is nothing to test, and p is 1.
    """
    d = np.asarray(diff, dtype=np.float64)
    if d.size < MIN_SUBJECTS_FOR_TEST:
        return np.nan, np.nan
    if not np.any(d):
        return 0.0, 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # scipy warns about ties and zeros; both are expected with accuracies
        result = stats.wilcoxon(d, zero_method="wilcox")
    return float(result.statistic), float(result.pvalue)


def _select(summary: pd.DataFrame, where: dict) -> pd.DataFrame:
    mask = np.ones(len(summary), dtype=bool)
    for col, value in where.items():
        mask &= (summary[col] == value).to_numpy()
    return summary[mask]


def paired_differences(summary: pd.DataFrame, metric: str, a: dict, b: dict, by: list[str]) -> pd.DataFrame:
    """metric(a) and metric(b) side by side for every subject and group: columns [*by, subject, a, b, diff]."""
    keys = [*by, "subject"]
    left = _select(summary, a)[[*keys, metric]].rename(columns={metric: "a"})
    right = _select(summary, b)[[*keys, metric]].rename(columns={metric: "b"})
    out = left.merge(right, on=keys, validate="one_to_one")
    out["diff"] = out["a"] - out["b"]
    return out


def paired_wilcoxon(summary: pd.DataFrame, metric: str, a: dict, b: dict, by: list[str]) -> pd.DataFrame:
    """Does pipeline `a` beat pipeline `b` across subjects, separately in every group of `by`?

    `a` and `b` pick rows of the summary, e.g. a={"decoder": "fbcca", "denoiser": "ica"}. Returns one row per
    group with n, both means, median and mean difference, a bootstrap interval of the mean difference, W, raw and
    Holm-adjusted p (over the groups in this table), and the rank-biserial effect size.
    """
    rows = []
    for group, g in paired_differences(summary, metric, a, b, by).groupby(by, sort=True):
        d = g["diff"].to_numpy()
        W, p = wilcoxon_p(d)
        mean, lo, hi = bootstrap_ci(d)
        rows.append(
            {
                **dict(zip(by, group if isinstance(group, tuple) else (group,), strict=True)),
                "n": len(d),
                "mean_a": g["a"].mean(),
                "mean_b": g["b"].mean(),
                "median_diff": float(np.median(d)),
                "mean_diff": mean,
                "ci_lo": lo,
                "ci_hi": hi,
                "W": W,
                "p_raw": p,
                "rank_biserial": rank_biserial(d),
            }
        )
    out = pd.DataFrame(rows)
    if len(out):
        out.insert(out.columns.get_loc("p_raw") + 1, "p_holm", holm(out["p_raw"].to_numpy()))
    return out


def ci_table(summary: pd.DataFrame, by: list[str], metrics: tuple[str, ...] = ("accuracy", "itr_bpm")) -> pd.DataFrame:
    """Mean and bootstrap interval of each metric for every pipeline and condition."""
    rows = []
    for group, g in summary.groupby(by, sort=True):
        row = dict(zip(by, group, strict=True)) | {"n": len(g)}
        for m in metrics:
            row[f"{m}_mean"], row[f"{m}_lo"], row[f"{m}_hi"] = bootstrap_ci(g[m].to_numpy())
        rows.append(row)
    return pd.DataFrame(rows)
