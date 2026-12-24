"""Every file the app reads goes through here, so the total stays small and is easy to check."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from app.files import FIGURES, REPO_URL, RESULTS, ROOT, SAMPLE, SUMMARIES, app_files
from ssvep_bench.data.artifacts import ArtifactPools

__all__ = ["FIGURES", "REPO_URL", "ROOT", "app_files", "load_json", "load_npz", "load_sample", "load_snippets", "load_summary", "load_table", "pct", "pp"]  # fmt: skip


@st.cache_data
def load_summary(path: str | None = None) -> tuple[pd.DataFrame, str]:
    """Per-subject accuracy and ITR, from the best run that is present: (table, file name)."""
    candidates = [Path(path)] if path else [RESULTS / n for n in SUMMARIES]
    for p in candidates:
        if p.is_file():
            return pd.read_csv(p), p.name
    raise FileNotFoundError("no summary file in results/; run scripts/run_benchmark.py first")


@st.cache_data
def load_table(name: str) -> pd.DataFrame | None:
    """A CSV from results/, or None if that step has not been run."""
    path = RESULTS / name
    return pd.read_csv(path) if path.is_file() else None


@st.cache_data
def load_json(name: str) -> dict:
    path = RESULTS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


@st.cache_data
def load_sample() -> dict[str, np.ndarray]:
    """Two real subjects, one block each: X (2, 40, 16, 350) in microvolts, plus their ids."""
    with np.load(SAMPLE / "sample_trials.npz") as z:
        return {k: z[k].astype(np.float64) if z[k].dtype.kind == "f" else z[k] for k in z.files}


@st.cache_resource
def load_snippets() -> ArtifactPools:
    """A hundred blinks and a hundred muscle segments, in the form the injector expects."""
    with np.load(SAMPLE / "artifact_snippets.npz") as z:
        return ArtifactPools(z["eog"].astype(np.float32), z["emg"].astype(np.float32), None, "eegdenoisenet")


@st.cache_data
def load_npz(name: str) -> dict[str, np.ndarray]:
    path = SAMPLE / name
    if not path.is_file():
        return {}
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def pct(x: float, digits: int = 0) -> str:
    """0.734 -> '73%'."""
    return f"{100 * x:.{digits}f}%"


def pp(x: float, digits: int = 1) -> str:
    """0.052 -> '+5.2 pp', with a real minus sign."""
    return f"{100 * x:+.{digits}f} pp".replace("-", "−")
