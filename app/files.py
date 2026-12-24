"""Which files the app reads, and where they are. No Streamlit in here, so scripts can use it too."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS, SAMPLE, FIGURES = ROOT / "results", ROOT / "sample", ROOT / "figures"
SUMMARIES = ("summary_default.csv", "summary_quick.csv", "summary_smoke.csv", "sample_summary.csv")
SAMPLE_FILES = ("sample_trials.npz", "artifact_snippets.npz", "ica_unmixing.npz", "ld_outputs.npz")
TABLES = ("summary_ci.csv", "stats_denoise_effect.csv", "stats_calibration_gap.csv", "breakdown_by_component.csv")
OTHER = ("headline.json", "run_manifest.json", "dataset_checks.json", "signal_audit_default.csv", "latency.csv")
REPO_URL = "https://github.com/rishav-singh15/ssvep-artifact-bench"


def app_files() -> list[Path]:
    """Every file the app may read, that exists."""
    summary = next((RESULTS / n for n in SUMMARIES if (RESULTS / n).is_file()), None)
    wanted = [summary, *(RESULTS / n for n in (*TABLES, *OTHER)), *(SAMPLE / n for n in SAMPLE_FILES)]
    wanted += [FIGURES / n for n in ("headline_delta_vs_snr.png", "ways_back.png")]
    return [p for p in wanted if p is not None and p.is_file()]


# What scripts/export_app_sample.py stores for the live demo page.
DEMO_SEED = 20261223
DEMO_LD_LEVELS = (5.0, 0.0, -5.0)  # the learned network's output is stored at these levels, mixed artifacts only
