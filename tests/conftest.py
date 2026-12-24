"""Shared fixtures. Everything here is synthetic, so the fast suite needs no download."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ssvep_bench.config import FREQS, FS, PHASES
from ssvep_bench.data.artifacts import synthetic_pools
from ssvep_bench.data.synthetic import make_synthetic_benchmark
from ssvep_bench.preprocessing import design_filter_bank

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache" / "benchmark"


@pytest.fixture
def rng():
    return np.random.default_rng(1234)


@pytest.fixture(scope="session")
def fb():
    return design_filter_bank()


@pytest.fixture(scope="session")
def pools():
    return synthetic_pools(n=300, seed=3)


@pytest.fixture(scope="session")
def synthetic():
    """Three synthetic subjects, {id: (16, 1500, 40, 6)}."""
    return make_synthetic_benchmark(n_subjects=3, seed=0)


@pytest.fixture(scope="session")
def sines():
    """One noiseless sine per target, on nine channels with their own gain and lag: (40, 9, 250)."""
    t = np.arange(FS) / FS
    gains = np.linspace(0.5, 1.5, 9)[:, None]
    lag = np.linspace(0, 0.6, 9)[:, None]
    return np.stack([gains * np.sin(2 * np.pi * f * t + p + lag) for f, p in zip(FREQS, PHASES, strict=True)])
