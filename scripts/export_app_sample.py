"""Write the small files the Streamlit app needs for its live demo.

    python scripts/export_app_sample.py

Two real subjects, one block each, 40 trials per block, cropped to 1.4 s and 16 channels. Everything the app
cannot compute for itself (it has no scikit-learn and no PyTorch) is worked out here and stored: one ICA
projection per person and condition, and the learned network's output at three artifact levels.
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

from app.files import DEMO_LD_LEVELS as LD_LEVELS  # noqa: E402
from app.files import DEMO_SEED as SEED  # noqa: E402
from app.files import SUMMARIES, app_files  # noqa: E402
from ssvep_bench.data.artifacts import ArtifactPools, inject, inject_trials, load_pools, trial_rng  # noqa: E402
from ssvep_bench.denoisers import ICADenoiser, make_denoiser  # noqa: E402
from ssvep_bench.evaluation import CachedBenchmark, load_long_trials  # noqa: E402

log = logging.getLogger("export_app_sample")
BLOCK = 0
N_SNIPPETS = 100
ICA_CONDITIONS = [(k, s) for k in ("eog", "emg", "pop", "drift", "mixed") for s in (5.0, 0.0, -5.0)]


def choose_subjects(results: Path) -> tuple[list[int], list[str]]:
    """A typical person and a difficult one, by clean FBCCA accuracy at 1 s: the median and the lower quartile."""
    path = next(results / n for n in SUMMARIES if (results / n).is_file())
    t = pd.read_csv(path)
    t = t[(t["decoder"] == "fbcca") & (t["denoiser"] == "none") & (t["artifact"] == "clean") & (t["window_s"] == 1.0)]
    ranked = t.sort_values(["accuracy", "subject"]).reset_index(drop=True)
    picks = [ranked.loc[round(0.5 * (len(ranked) - 1))], ranked.loc[round(0.25 * (len(ranked) - 1))]]
    notes = [
        f"{word}, {100 * p['accuracy']:.0f}% on clean trials"
        for word, p in zip(("typical", "difficult"), picks, strict=True)
    ]
    return [int(p["subject"]) for p in picks], notes


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache-dir", type=Path, default=ROOT / "data/cache/benchmark")
    p.add_argument("--edn-dir", type=Path, default=ROOT / "data/raw/eegdenoisenet")
    p.add_argument("--models-dir", type=Path, default=ROOT / "models")
    p.add_argument("--results-dir", type=Path, default=ROOT / "results")
    p.add_argument("--out", type=Path, default=ROOT / "sample")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args.out.mkdir(parents=True, exist_ok=True)

    subjects, notes = choose_subjects(args.results_dir)
    source, pools = CachedBenchmark(args.cache_dir), load_pools(args.edn_dir, "test")
    log.info("sample subjects %s (%s)", subjects, "; ".join(notes))

    rng = np.random.default_rng(SEED)

    def snippets(pool: np.ndarray) -> np.ndarray:
        seg = pool[np.sort(rng.choice(len(pool), N_SNIPPETS, replace=False))].astype(np.float64)
        seg -= seg.mean(axis=1, keepdims=True)
        return (seg / seg.std(axis=1, keepdims=True)).astype(np.float16)

    small = ArtifactPools(snippets(pools.eog), snippets(pools.emg), None, "eegdenoisenet")
    np.savez_compressed(args.out / "artifact_snippets.npz", eog=small.eog, emg=small.emg)

    X_all, projections, outputs = [], [], []
    for s in subjects:
        X, y, block = load_long_trials(source, s)
        first = X[block == BLOCK].astype(np.float16)  # trials come ordered by target
        X_all.append(first)
        projections.append([])
        for kind, snr in ICA_CONDITIONS:
            noisy, _ = inject_trials(X, y, block, s, kind, snr, pools, SEED)
            ica = ICADenoiser(seed=SEED % 10_000 + s, use_pop_rule=False).fit(noisy)
            projections[-1].append(ica.projection)
        if (args.models_dir / "ld_indomain_fold0.json").is_file():
            net = make_denoiser("ld_indomain", test_subject=s, models_dir=args.models_dir)
            per_target = np.empty((40, len(LD_LEVELS), 9, X.shape[-1]), dtype=np.float16)
            for k in range(40):
                for j, snr in enumerate(LD_LEVELS):
                    x = first[k].astype(np.float64)
                    noisy, _ = inject(x, "mixed", snr, small, trial_rng(SEED, s, BLOCK, k, snr, 0, "mixed"))
                    per_target[k, j] = net.transform(noisy[None])[0]
            outputs.append(per_target)

    np.savez_compressed(
        args.out / "sample_trials.npz",
        X=np.stack(X_all),
        subjects=np.array(subjects),
        block=BLOCK,
        notes=np.array(notes),
    )
    np.savez_compressed(
        args.out / "ica_unmixing.npz",
        projection=np.array(projections, dtype=np.float32),
        conditions=np.array([f"{k}|{s:g}" for k, s in ICA_CONDITIONS]),
    )
    if outputs:
        np.savez_compressed(args.out / "ld_outputs.npz", outputs=np.stack(outputs), levels=np.array(LD_LEVELS))

    # A few subjects' worth of the summary, so the app and its test work even in a checkout without a full run.
    path = next(args.results_dir / n for n in SUMMARIES if (args.results_dir / n).is_file())
    summary = pd.read_csv(path)
    keep = sorted(summary["subject"].unique())[:6]
    summary[summary["subject"].isin(keep)].to_csv(args.results_dir / "sample_summary.csv", index=False)

    sample_mb = sum(f.stat().st_size for f in args.out.glob("*.npz")) / 1e6
    total_mb = sum(f.stat().st_size for f in app_files()) / 1e6
    log.info("sample/ holds %.1f MB; the app reads %.1f MB in total", sample_mb, total_mb)
    assert sample_mb < 5, "sample/ must stay below 5 MB"
    assert total_mb < 30, "the app must read less than 30 MB"


if __name__ == "__main__":
    main()
