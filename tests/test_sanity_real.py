"""Clean-data accuracy against what other groups have published for this dataset.

If these fail, no artifact result means anything. Run with `pytest -m real`.
"""

import numpy as np
import pytest
from conftest import CACHE

from ssvep_bench.config import OCC_IDX
from ssvep_bench.data.benchmark import available_subjects
from ssvep_bench.evaluation import (
    CachedBenchmark,
    Context,
    TrainedModels,
    build_xs_pool,
    decode,
    load_long_trials,
    models_for,
)
from ssvep_bench.preprocessing import apply_filter_bank, design_filter_bank

pytestmark = pytest.mark.real


@pytest.fixture(scope="module")
def clean():
    """Mean accuracy per (decoder, window) over all cached subjects."""
    subjects = available_subjects(CACHE)
    if len(subjects) < 5:
        pytest.skip("fewer than 5 real subjects are cached")
    fb, source = design_filter_bank(), CachedBenchmark(CACHE)
    ctx = Context(None, source, None, fb, [], None, xs_pool=build_xs_pool(source, subjects, fb, [1.0]))
    windows = {"fbcca": (0.2, 1.0), "etrca": (1.0,), "xs_etrca": (1.0,)}
    acc = []
    for s in subjects:
        X, y, block = load_long_trials(source, s)
        models: TrainedModels = models_for(ctx, s)
        scores = decode(apply_filter_bank(X[:, OCC_IDX], fb), y, block, windows, models)
        acc.append({k: np.mean(v.argmax(1) == y) for k, v in scores.items()})
    return {k: float(np.mean([a[k] for a in acc])) for k in acc[0]}


def test_calibrated_etrca(clean):
    assert 0.85 <= clean["etrca", 1.0] <= 0.98


def test_fbcca(clean):
    assert 0.65 <= clean["fbcca", 1.0] <= 0.93


def test_fbcca_needs_time(clean):
    assert clean["fbcca", 0.2] < clean["fbcca", 1.0] - 0.25


def test_borrowed_templates_are_worse_than_ones_own(clean):
    assert clean["xs_etrca", 1.0] < clean["etrca", 1.0]
