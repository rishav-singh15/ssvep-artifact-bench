"""Smaller questions on the side, each answered in minutes.

python scripts/run_ablations.py            # all of them
python scripts/run_ablations.py ica        # one of them

sanity     clean accuracy at 0.5 and 1.0 s, the two windows other groups report   -> sanity_clean.csv
ica        how much do the ICA thresholds matter? five subjects                    -> ablation_ica_thresholds.csv
simple     would two lines of code do what the network does?                       -> ablation_simple_fixes.csv
where      denoise the calibration trials, the live trials, or both?               -> ablation_where_to_denoise.csv
harmonics  how much of each harmonic of the response survives a denoiser           -> ablation_harmonics_kept.csv
training   cross-subject eTRCA taught on noisy instead of clean recordings         -> ablation_xs_training.csv
latency    how long one decision takes on this CPU, on one thread                  -> latency.csv
"""

from __future__ import annotations

import os

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_name, "1")  # latency is quoted per core, and results repeat exactly

import argparse  # noqa: E402
import itertools  # noqa: E402
import logging  # noqa: E402
import multiprocessing  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import signal  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ssvep_bench.config import FREQS, FS, OCC_IDX, group_folds  # noqa: E402
from ssvep_bench.data.artifacts import inject_trials, load_pools, pools_available, synthetic_pools  # noqa: E402
from ssvep_bench.decoders.cca import band_correlations, fuse_fbcca  # noqa: E402
from ssvep_bench.decoders.trca import (  # noqa: E402
    CrossSubjectETRCA,
    TRCADecoder,
    TRCAStats,
    leave_one_block_out_scores,
)
from ssvep_bench.denoisers import ICADenoiser, make_denoiser  # noqa: E402
from ssvep_bench.denoisers.learned import find_model  # noqa: E402
from ssvep_bench.evaluation import CachedBenchmark, load_long_trials  # noqa: E402
from ssvep_bench.metrics import itr_bits_per_min  # noqa: E402
from ssvep_bench.preprocessing import apply_filter_bank, crop_window, design_filter_bank  # noqa: E402

log = logging.getLogger("ablations")
SEED = 20261223


def sanity(source, pools, fb, args) -> pd.DataFrame:
    """Every subject, clean, at the windows used in the TDCA paper's comparison."""
    rows = []
    for s in source.subjects:
        X, y, block = load_long_trials(source, s)
        fbx = apply_filter_bank(X[:, OCC_IDX], fb)
        for T in (0.5, 1.0):
            Xw = crop_window(fbx, T)
            for name, scores in (
                ("fbcca", fuse_fbcca(band_correlations(Xw))),
                ("etrca", leave_one_block_out_scores(Xw, y, block, ("etrca",))["etrca"]),
            ):
                acc = float(np.mean(scores.argmax(1) == y))
                rows.append(
                    {
                        "subject": s,
                        "decoder": name,
                        "window_s": T,
                        "accuracy": acc,
                        "itr_bpm": itr_bits_per_min(acc, 40, T),
                    }
                )
    return pd.DataFrame(rows)


def ica(source, pools, fb, args) -> pd.DataFrame:
    """The muscle threshold at 0.5, 0.6 and 0.7, with and without the pop rule. Reported, not used for tuning."""
    subjects = [fold[0] for fold in group_folds(source.subjects)]
    rows = []
    for s in subjects:
        X, y, block = load_long_trials(source, s)
        for snr in (0.0, -5.0):
            noisy, _ = inject_trials(X, y, block, s, "mixed", snr, pools, SEED)
            for thr in (0.5, 0.6, 0.7):
                fitted = ICADenoiser(hf_ratio_thr=thr, seed=SEED % 10_000 + s).fit(noisy)
                for pop_rule in (True, False):
                    den = fitted.with_pop_rule(pop_rule)
                    Xw = crop_window(apply_filter_bank(den.transform(noisy), fb), 1.0)
                    rows.append(
                        {
                            "subject": s,
                            "snr_db": snr,
                            "hf_ratio_thr": thr,
                            "pop_rule": pop_rule,
                            "n_rejected": den.info["n_rejected"],
                            "fbcca": float(np.mean(fuse_fbcca(band_correlations(Xw)).argmax(1) == y)),
                            "etrca": float(
                                np.mean(leave_one_block_out_scores(Xw, y, block, ("etrca",))["etrca"].argmax(1) == y)
                            ),
                        }
                    )
        log.info("ICA thresholds: subject %d done", s)
    return pd.DataFrame(rows)


def simple(source, pools, fb, args) -> pd.DataFrame:
    """The learned denoiser against two fixes that need no training at all.

    lowpass_*  a fourth-order Butterworth low-pass on the raw trial. Muscle noise lives at high frequencies, so
               perhaps throwing those away is all the network does.
    unit_rms   every trial scaled to the same size in every sub-band. A few very loud trials can own a covariance
               matrix, so perhaps turning them down is all it takes. FBCCA ignores scale and is left out of this one.
    """
    rows, snr = [], -5.0
    for s in source.subjects:
        X, y, block = load_long_trials(source, s)
        noisy, _ = inject_trials(X, y, block, s, "mixed", snr, pools, SEED)
        raw = noisy[:, OCC_IDX]
        versions = {"none": raw}
        for cutoff in (20, 30, 45):
            sos = signal.butter(4, cutoff, btype="lowpass", fs=FS, output="sos")
            versions[f"lowpass_{cutoff}"] = signal.sosfiltfilt(sos, raw, axis=-1)
        for name in _learned(source, args):
            versions[name] = make_denoiser(name, test_subject=s, models_dir=args.models_dir).transform(noisy)
        for name, Z in versions.items():
            fbx = apply_filter_bank(Z, fb)
            for T in (0.6, 1.0):
                Xw = crop_window(fbx, T)
                scaled = Xw / np.sqrt(np.mean(Xw**2, axis=(2, 3), keepdims=True))
                scores = {
                    ("fbcca", False): fuse_fbcca(band_correlations(Xw)),
                    ("etrca", False): leave_one_block_out_scores(Xw, y, block, ("etrca",))["etrca"],
                    ("etrca", True): leave_one_block_out_scores(scaled, y, block, ("etrca",))["etrca"],
                }
                for (decoder, unit_rms), sc in scores.items():
                    acc = float(np.mean(sc.argmax(1) == y))
                    rows.append(
                        {
                            "subject": s,
                            "snr_db": snr,
                            "window_s": T,
                            "decoder": decoder,
                            "fix": name,
                            "unit_rms": unit_rms,
                            "accuracy": acc,
                        }
                    )
    return pd.DataFrame(rows)


def _learned(source, args) -> list[str]:
    """The learned denoisers that have a network for every subject."""
    return [n for n in ("ld_edn", "ld_indomain") if all(find_model(n, s, args.models_dir) for s in source.subjects)]


def _where_one(job: tuple) -> list[dict]:
    """The `where` study for one subject."""
    source, pools, fb, models_dir, use_network, s = job
    X, y, block = load_long_trials(source, s)
    clean = apply_filter_bank(X[:, OCC_IDX], fb)
    rows = []
    for artifact, snr in [("mixed", v) for v in (5.0, 0.0, -5.0, -10.0)] + [("pop", 0.0), ("emg", 0.0)]:
        noisy, records = inject_trials(X, y, block, s, artifact, snr, pools, SEED)
        muscle = np.array(["emg" in r["components"] for r in records])
        bands = {"clean": clean, "noisy": apply_filter_bank(noisy[:, OCC_IDX], fb)}
        if use_network and artifact == "mixed":
            network = make_denoiser("ld_edn", test_subject=s, models_dir=models_dir)
            bands["ld_edn"] = apply_filter_bank(network.transform(noisy), fb)
        for T in (0.6, 1.0):
            Xw = {k: crop_window(v, T) for k, v in bands.items()}
            for calibration, live in itertools.product(Xw, Xw):
                if live == "clean" and artifact == "mixed":
                    continue
                hit = np.zeros(len(y), dtype=bool)
                for b in np.unique(block):
                    train, test = block != b, block == b
                    model = TRCADecoder(ensemble=True).fit(Xw[calibration][:, train], y[train])
                    hit[test] = model.predict(Xw[live][:, test]) == y[test]
                rows.append(
                    {
                        "subject": s,
                        "artifact": artifact,
                        "snr_db": snr,
                        "window_s": T,
                        "calibration": calibration,
                        "live": live,
                        "accuracy": hit.mean(),
                        "accuracy_with_muscle": hit[muscle].mean() if muscle.any() else np.nan,
                        "accuracy_without_muscle": hit[~muscle].mean() if (~muscle).any() else np.nan,
                    }
                )
    return rows


def where(source, pools, fb, args) -> pd.DataFrame:
    """Calibrated eTRCA with different care taken of its calibration and of its live trials.

    Mixed artifacts at every level: calibration is as noisy as the live trials, noisy but denoised (generic
    network), or recorded without artifacts; live trials are noisy, with or without the denoiser. Pops alone and
    muscle alone at 0 dB: the artifact is in the calibration, in the live trials, in both or in neither.
    Leave-one-block-out throughout. The last two columns split the live trials by whether they got muscle noise.
    """
    use_network = "ld_edn" in _learned(source, args)
    jobs = [(source, pools, fb, args.models_dir, use_network, s) for s in source.subjects]
    n_jobs = getattr(args, "jobs", 1)
    if n_jobs > 1:
        with ProcessPoolExecutor(n_jobs, multiprocessing.get_context("spawn")) as pool:
            return pd.DataFrame([row for rows in pool.map(_where_one, jobs) for row in rows])
    return pd.DataFrame([row for job in jobs for row in _where_one(job)])


def harmonics(source, pools, fb, args) -> pd.DataFrame:
    """Give each denoiser clean trials and measure what is left of the response at 1, 2, ... 5 times the flicker.

    The response is the average over a person's six trials per target, projected on the exact frequency; averaging
    first keeps background EEG out of the ratio. 1.0 means untouched. Values are pooled over electrodes and targets.
    """
    names = ["regression", *_learned(source, args)]
    t = np.arange(250) / 250
    rows = []
    for s in source.subjects:
        X, y, _ = load_long_trials(source, s)
        versions = {"none": X[:, OCC_IDX]}
        for name in names:
            versions[name] = make_denoiser(name, test_subject=s, models_dir=args.models_dir).transform(X)
        size: dict[tuple[str, int], float] = {}
        for name, Z in versions.items():
            evoked = np.stack([crop_window(Z[y == k], 1.0).mean(axis=0) for k in range(40)])  # (40, 9, 250)
            evoked = evoked - evoked.mean(axis=-1, keepdims=True)
            for h in range(1, 6):
                probe = np.exp(-2j * np.pi * h * FREQS[:, None] * t) / t.size
                size[name, h] = float(np.mean(np.abs(np.einsum("kct,kt->kc", evoked, probe)) ** 2))
        for name in names:
            for h in range(1, 6):
                rows.append(
                    {
                        "subject": s,
                        "denoiser": name,
                        "harmonic": h,
                        "amplitude_kept": np.sqrt(size[name, h] / size["none", h]),
                    }
                )
    return pd.DataFrame(rows)


def training(source, pools, fb, args) -> pd.DataFrame:
    """Borrowed templates learned from clean recordings, or from recordings as noisy as the ones they will meet.

    The training subjects get their own artifact draws and the same denoiser as the test subject. Only the generic
    network takes part. The in-domain network that cleans a training subject has seen the test subject's fold, and
    that would be a leak, if a roundabout one.
    """
    subjects, windows, snr = source.subjects, (0.6, 1.0), -5.0
    names = ["none", *[n for n in _learned(source, args) if n == "ld_edn"]]
    stats: dict[tuple[str, float], dict[int, TRCAStats]] = defaultdict(dict)
    trials: dict[tuple[str, float, int], np.ndarray] = {}
    y = None
    for s in subjects:
        X, y, block = load_long_trials(source, s)
        noisy, _ = inject_trials(X, y, block, s, "mixed", snr, pools, SEED)
        versions = {"clean": X[:, OCC_IDX]}
        for name in names:
            versions[name] = make_denoiser(name, test_subject=s, models_dir=args.models_dir).transform(noisy)
        for name, Z in versions.items():
            fbx = apply_filter_bank(Z, fb)
            for T in windows:
                Xw = crop_window(fbx, T)
                stats[name, T][s] = TRCAStats.from_trials(Xw, y, [s])
                if name != "clean":
                    trials[name, T, s] = Xw.astype(np.float32)
    rows = []
    for name in names:
        for T in windows:
            for taught_on in ("clean", name):
                per_subject = stats[taught_on, T]
                pool = sum([per_subject[s] for s in subjects[1:]], start=per_subject[subjects[0]])
                for s in subjects:
                    model = CrossSubjectETRCA().fit_pool(pool.without(per_subject[s]), test_subject=s)
                    rows.append(
                        {
                            "subject": s,
                            "denoiser": name,
                            "trained_on": "clean" if taught_on == "clean" else "same noise and denoiser",
                            "snr_db": snr,
                            "window_s": T,
                            "accuracy": float(np.mean(model.predict(trials[name, T, s]) == y)),
                        }
                    )
    return pd.DataFrame(rows)


def latency(source, pools, fb, args) -> pd.DataFrame:
    """Median time for one trial, step by step. Fitting ICA and TRCA is not included; that happens beforehand."""
    s = source.subjects[0]
    X, y, block = load_long_trials(source, s)
    noisy, _ = inject_trials(X, y, block, s, "mixed", 0.0, pools, SEED)
    T = 1.0
    fbx = apply_filter_bank(noisy[:, OCC_IDX], fb)
    trca = TRCADecoder(ensemble=True).fit(crop_window(fbx, T), y)
    regression, ica_model = make_denoiser("regression"), ICADenoiser(seed=0, use_pop_rule=False).fit(noisy)
    steps = {
        "denoise: regression": lambda i: regression.transform(noisy[i : i + 1]),
        "denoise: ICA projection": lambda i: ica_model.transform(noisy[i : i + 1]),
        "filter bank, 5 bands": lambda i: apply_filter_bank(noisy[i : i + 1, OCC_IDX], fb),
        "decode: FBCCA, 1 s": lambda i: fuse_fbcca(band_correlations(crop_window(fbx[:, i : i + 1], T))),
        "decode: eTRCA, 1 s": lambda i: trca.decision_scores(crop_window(fbx[:, i : i + 1], T)),
    }
    path = find_model("ld_indomain", s, args.models_dir)
    if path is not None:
        from ssvep_bench.denoisers.learned import LearnedDenoiser

        if path.suffix == ".pt":
            import torch

            torch.set_num_threads(1)
        network = LearnedDenoiser(path)
        steps["denoise: learned network, 9 channels"] = lambda i: network.transform(noisy[i : i + 1])
    rows = []
    for name, step in steps.items():
        for i in range(10):
            step(i)
        times = []
        for i in range(200):
            start = time.perf_counter()
            step(i)
            times.append(1000 * (time.perf_counter() - start))
        rows.append({"step": name, "median_ms": np.median(times), "p95_ms": np.quantile(times, 0.95), "n": len(times)})
    return pd.DataFrame(rows).sort_values("step", ignore_index=True)


STUDIES = {
    "sanity": (sanity, "sanity_clean.csv"),
    "ica": (ica, "ablation_ica_thresholds.csv"),
    "simple": (simple, "ablation_simple_fixes.csv"),
    "where": (where, "ablation_where_to_denoise.csv"),
    "harmonics": (harmonics, "ablation_harmonics_kept.csv"),
    "training": (training, "ablation_xs_training.csv"),
    "latency": (latency, "latency.csv"),
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("which", nargs="*", help=f"any of {', '.join(STUDIES)}; nothing means all")
    p.add_argument("--results-dir", type=Path, default=ROOT / "results")
    p.add_argument("--cache-dir", type=Path, default=ROOT / "data/cache/benchmark")
    p.add_argument("--edn-dir", type=Path, default=ROOT / "data/raw/eegdenoisenet")
    p.add_argument("--models-dir", type=Path, default=ROOT / "models")
    p.add_argument("--jobs", type=int, default=2, help="processes for the slowest study")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    unknown = set(args.which) - set(STUDIES)
    if unknown:
        p.error(f"unknown study {sorted(unknown)}")

    source = CachedBenchmark(args.cache_dir)
    if len(source.subjects) < 5:
        sys.exit("at least 5 cached subjects are needed; run scripts/download_data.py")
    pools = load_pools(args.edn_dir, "test") if pools_available(args.edn_dir) else synthetic_pools()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    for name in args.which or STUDIES:
        study, filename = STUDIES[name]
        start = time.time()
        table = study(source, pools, design_filter_bank(), args)
        table.to_csv(args.results_dir / filename, index=False, float_format="%.6g")
        log.info("%s -> %s (%d rows, %.0f s)", name, filename, len(table), time.time() - start)


if __name__ == "__main__":
    main()
