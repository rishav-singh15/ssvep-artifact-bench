"""Turn a run's summary into tests, intervals and breakdowns.

    python scripts/run_stats.py --name default

Reads results/summary_{name}.csv (and, for one breakdown, the per-trial predictions) and writes

    stats_denoise_effect.csv    each denoiser against doing nothing, per decoder, window and artifact level
    stats_calibration_gap.csv   calibration-free decoding, denoised, against calibrated decoding
    summary_ci.csv              mean accuracy and ITR of every pipeline, with 95% intervals
    breakdown_by_component.csv  mixed trials split by whether muscle noise was in them
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ssvep_bench.evaluation import COMPONENT_BIT  # noqa: E402
from ssvep_bench.stats import bootstrap_ci, ci_table, holm, paired_wilcoxon  # noqa: E402

log = logging.getLogger("run_stats")
PIPELINE = ["decoder", "denoiser", "artifact", "snr_db", "window_s", "protocol"]


def denoise_effect(summary: pd.DataFrame) -> pd.DataFrame:
    """Every denoiser against `none`. Holm runs within a decoder over denoisers x windows x levels (mixed only)."""
    tables = []
    for decoder in summary["decoder"].unique():
        for denoiser in [d for d in summary["denoiser"].unique() if d != "none"]:
            t = paired_wilcoxon(
                summary,
                "accuracy",
                {"decoder": decoder, "denoiser": denoiser},
                {"decoder": decoder, "denoiser": "none"},
                ["artifact", "snr_db", "window_s"],
            )
            if len(t):
                t.insert(0, "denoiser", denoiser)
                t.insert(0, "decoder", decoder)
                tables.append(t)
    out = pd.concat(tables, ignore_index=True)
    out["p_holm"] = np.nan
    # The planned family is the headline condition. Clean and single-artifact rows are a family of their own.
    family = out["decoder"] + np.where(out["artifact"] == "mixed", ":mixed", ":other")
    for _, idx in out.groupby(family).groups.items():
        out.loc[idx, "p_holm"] = holm(out.loc[idx, "p_raw"].to_numpy())
    return out.rename(columns={"mean_a": "mean_denoised", "mean_b": "mean_none"})


def calibration_gap(summary: pd.DataFrame) -> pd.DataFrame:
    """FBCCA with its best denoiser against calibrated eTRCA with none.

    Which denoiser is "best" is decided per condition by mean accuracy, on the same subjects. That favours the
    calibration-free side a little, so `best_if_left_out` says how many subjects would have picked the same one
    from everybody else's results.
    """
    rows = []
    for (artifact, snr, T), g in summary.groupby(["artifact", "snr_db", "window_s"], sort=True):
        wide = g.pivot_table(index="subject", columns=["decoder", "denoiser"], values="accuracy")
        if "fbcca" not in wide or "etrca" not in wide:
            continue
        candidates = wide["fbcca"].drop(columns="none", errors="ignore")
        if candidates.empty:
            continue
        best = candidates.mean().idxmax()
        others = (candidates.sum() - candidates) / (len(candidates) - 1) if len(candidates) > 1 else candidates
        cell = {"artifact": artifact, "snr_db": snr, "window_s": T}
        t = paired_wilcoxon(
            g, "accuracy", {"decoder": "fbcca", "denoiser": best}, {"decoder": "etrca", "denoiser": "none"},
            ["artifact", "snr_db", "window_s"],
        ).iloc[0]  # fmt: skip
        plain = wide["fbcca"]["none"] - wide["etrca"]["none"]
        both = wide["etrca"].drop(columns="none")
        rows.append(
            cell
            | {
                "n": int(t["n"]),
                "fbcca_best_denoiser": best,
                "best_if_left_out": int((others.idxmax(axis=1) == best).sum()),
                "fbcca_none_acc": wide["fbcca"]["none"].mean(),
                "fbcca_best_acc": t["mean_a"],
                "etrca_none_acc": t["mean_b"],
                "etrca_best_denoiser": both.mean().idxmax(),
                "etrca_best_acc": both.mean().max(),
                "gap_before": plain.mean(),
                "gap_after": t["mean_diff"],
                "gap_after_ci_lo": t["ci_lo"],
                "gap_after_ci_hi": t["ci_hi"],
                "gap_after_median": t["median_diff"],
                "W": t["W"],
                "p_raw": t["p_raw"],
                "rank_biserial": t["rank_biserial"],
            }
        )
    out = pd.DataFrame(rows)
    if len(out):
        out.insert(out.columns.get_loc("p_raw") + 1, "p_holm", holm(out["p_raw"].to_numpy()))
    return out


def by_component(pred: pd.DataFrame) -> pd.DataFrame:
    """Accuracy on mixed trials with and without muscle noise, per subject first, then across subjects."""
    mixed = pred[pred["artifact"] == "mixed"]
    if mixed.empty:
        return pd.DataFrame()
    mixed = mixed.assign(has_emg=(mixed["components"] & COMPONENT_BIT["emg"]) > 0)
    keys = ["decoder", "denoiser", "snr_db", "window_s", "has_emg"]
    per_subject = mixed.groupby([*keys, "subject"], observed=True)["correct"].agg(["mean", "size"]).reset_index()
    rows = []
    for group, g in per_subject.groupby(keys, observed=True):
        mean, lo, hi = bootstrap_ci(g["mean"].to_numpy())
        rows.append(
            dict(zip(keys, group, strict=True))
            | {"n_subjects": len(g), "n_trials": int(g["size"].sum()), "accuracy": mean, "ci_lo": lo, "ci_hi": hi}
        )
    out = pd.DataFrame(rows)
    out["window_s"] = out["window_s"].astype(float).round(3)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="default", help="which run to read: summary_{name}.csv")
    p.add_argument("--results-dir", type=Path, default=ROOT / "results")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    out = args.results_dir
    summary = pd.read_csv(out / f"summary_{args.name}.csv")

    def write(table: pd.DataFrame, name: str) -> None:
        table.to_csv(out / name, index=False, float_format="%.6g")
        log.info("%s: %d rows", name, len(table))

    write(denoise_effect(summary), "stats_denoise_effect.csv")
    write(calibration_gap(summary), "stats_calibration_gap.csv")
    write(ci_table(summary, PIPELINE), "summary_ci.csv")
    raw = out / f"raw_predictions_{args.name}.parquet"
    if raw.is_file():
        write(by_component(pd.read_parquet(raw)), "breakdown_by_component.csv")


if __name__ == "__main__":
    main()
