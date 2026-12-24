"""Ask the recordings whether the constants in config.py are true.

    python scripts/check_dataset.py

Channel numbers, target order, stimulus phases and the visual latency are all things one can copy wrongly from a
paper without noticing. Each of them leaves a trace in the EEG, so this script looks for the traces and writes
what it finds to results/dataset_checks.json.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ssvep_bench.config import (  # noqa: E402
    FREQS,
    FS,
    KEEP_CH,
    KEEP_NAMES,
    LATENCY_S,
    N_TARGETS,
    OCC_IDX,
    ONSET_SAMPLE,
    OZ,
    PHASES,
    WINDOW_START,
)
from ssvep_bench.data.artifacts import load_pools, pools_available  # noqa: E402
from ssvep_bench.data.benchmark import available_subjects, load_subject, read_loc_labels  # noqa: E402
from ssvep_bench.metrics import wideband_snr_db  # noqa: E402
from ssvep_bench.preprocessing import long_segment  # noqa: E402


def fit_latency(coef: np.ndarray, phases: np.ndarray) -> tuple[float, float]:
    """The delay that best explains the measured phases, and how well it does (0 = not at all, 1 = perfectly).

    A response that starts tau seconds late lags the stimulus by 2*pi*f*tau. If `phases` are the phases that
    were really shown, one tau lines up all 40 targets.
    """
    taus = np.linspace(0.05, 0.30, 501)
    unit = coef / np.abs(coef)
    fit = np.abs(np.mean(unit * np.exp(-1j * (phases - 2 * np.pi * FREQS * taus[:, None])), axis=1))
    return float(taus[fit.argmax()]), float(fit.max())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache-dir", type=Path, default=ROOT / "data/cache/benchmark")
    p.add_argument("--loc", type=Path, default=ROOT / "data/raw/benchmark/64-channels.loc")
    p.add_argument("--edn-dir", type=Path, default=ROOT / "data/raw/eegdenoisenet")
    p.add_argument("--out", type=Path, default=ROOT / "results/dataset_checks.json")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    t = np.arange(5 * FS) / FS
    probe = np.exp(-2j * np.pi * np.outer(FREQS, t)) / t.size  # (40, 1250)
    by_index = (0.5 * np.pi * np.arange(N_TARGETS)) % (2 * np.pi)
    own_peak, latency, fit_true, fit_index, spectrum, rms, loud, snr = [], [], [], [], [], [], [], []
    subjects = available_subjects(args.cache_dir)
    for s in subjects:
        data = load_subject(s, args.cache_dir)
        oz = data[OZ, ONSET_SAMPLE : ONSET_SAMPLE + t.size].astype(np.float64)  # (1250, 40, 6)
        coef = probe @ oz.mean(axis=-1)  # (40 probes, 40 targets)
        own_peak.append(np.mean(np.abs(coef).argmax(axis=0) == np.arange(N_TARGETS)))
        own = np.diagonal(coef) * np.exp(0.5j * np.pi)  # phase of a sine, not of a cosine
        tau, r = fit_latency(own, PHASES)
        latency.append(tau)
        fit_true.append(r)
        fit_index.append(fit_latency(own, by_index)[1])
        f, P = signal.welch(oz.reshape(t.size, -1), fs=FS, nperseg=500, axis=0)
        spectrum.append(P.mean(axis=1))
        rms.append(np.sqrt(np.mean((oz - oz.mean(axis=0)) ** 2)))
        start = WINDOW_START
        snr.append(
            np.median(
                [
                    wideband_snr_db(data[OZ, start : start + FS, k, b], FREQS[k])
                    for k in range(N_TARGETS)
                    for b in range(6)
                ]
            )
        )
        # "Clean" is a manner of speaking. Count trials that are far louder than this person's usual one.
        trial = long_segment(data[OCC_IDX].transpose(2, 3, 0, 1)).astype(np.float64)
        level = np.sqrt(np.mean((trial - trial.mean(axis=-1, keepdims=True)) ** 2, axis=(2, 3)))
        loud.append(int((level > 5 * np.median(level)).sum()))
    P = np.mean(spectrum, axis=0)
    around = (P[f == 45][0] + P[f == 55][0]) / 2

    checks = {
        "n_subjects": len(subjects),
        "targets_whose_strongest_design_frequency_is_their_own": round(float(np.mean(own_peak)), 3),
        "visual_latency_s_mean": round(float(np.mean(latency)), 3),
        "visual_latency_s_sd": round(float(np.std(latency, ddof=1)), 3),
        "visual_latency_s_assumed": LATENCY_S,
        "phase_fit_if_phase_follows_frequency_order": round(float(np.mean(fit_true)), 3),
        "phase_fit_if_phase_follows_array_order": round(float(np.mean(fit_index)), 3),
        "power_at_50hz_relative_to_45_and_55hz_db": round(float(10 * np.log10(P[f == 50][0] / around)), 1),
        "oz_rms_uv_median": round(float(np.median(rms)), 1),
        "evoked_against_everything_else_at_oz_1s_db": round(float(np.median(snr)), 1),
        "clean_trials_over_5x_the_subjects_median_rms": int(np.sum(loud)),
        "trials_in_total": 240 * len(subjects),
        "subjects_with_such_trials": int(np.sum(np.array(loud) > 0)),
    }
    if pools_available(args.edn_dir):
        pools = load_pools(args.edn_dir, "test")
        for kind, segments in (("blink", pools.eog), ("muscle", pools.emg)):
            f, P = signal.welch(segments, fs=FS, nperseg=FS, axis=1)
            per_segment = P[:, (f >= 6) & (f <= 90)].sum(axis=1) / P.sum(axis=1)
            checks[f"share_of_{kind}_power_between_6_and_90hz"] = round(float(per_segment.mean()), 3)
    if args.loc.is_file():
        labels = [x.upper() for x in read_loc_labels(args.loc)]
        found = {name: labels[i] for name, i in zip(KEEP_NAMES, KEEP_CH, strict=True)}
        checks["channel_names_match_loc_file"] = all(k.upper() == v for k, v in found.items())
        checks["electrode_at_index_24_and_32"] = [labels[24], labels[32]]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(checks, indent=1), encoding="utf-8")
    logging.info(json.dumps(checks, indent=1))


if __name__ == "__main__":
    main()
