import numpy as np
import pandas as pd
import pytest

from ssvep_bench.stats import bootstrap_ci, holm, paired_wilcoxon, rank_biserial, wilcoxon_p


def test_holm_known_answer():
    np.testing.assert_allclose(holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])


def test_holm_ignores_tests_that_were_not_run():
    out = holm(np.array([0.01, np.nan, 0.04]))
    np.testing.assert_allclose(out[[0, 2]], [0.02, 0.04])
    assert np.isnan(out[1])


def test_wilcoxon_edge_cases():
    assert wilcoxon_p(np.zeros(10)) == (0.0, 1.0)
    assert np.isnan(wilcoxon_p(np.arange(5.0))[1])  # five subjects: no test, only an interval
    assert wilcoxon_p(np.arange(1.0, 13.0))[1] < 0.001


def test_rank_biserial():
    assert rank_biserial(np.array([1, 2, 3.0])) == 1
    assert rank_biserial(np.array([-1, -2.0])) == -1
    assert rank_biserial(np.zeros(3)) == 0


def test_paired_wilcoxon_pairs_by_subject(rng):
    rows = []
    for s in range(12):
        base = rng.uniform(0.2, 0.8)
        for T in (0.4, 1.0):
            rows.append(dict(subject=s, decoder="fbcca", denoiser="none", window_s=T, accuracy=base))
            rows.append(
                dict(subject=s, decoder="fbcca", denoiser="ica", window_s=T, accuracy=base + (0.1 if T == 1 else 0))
            )
    table = pd.DataFrame(rows).sample(frac=1, random_state=0)  # row order must not matter
    out = paired_wilcoxon(
        table,
        "accuracy",
        {"decoder": "fbcca", "denoiser": "ica"},
        {"decoder": "fbcca", "denoiser": "none"},
        ["window_s"],
    ).set_index("window_s")
    assert out.loc[1.0, "mean_diff"] == pytest.approx(0.1) and out.loc[1.0, "rank_biserial"] == 1
    assert out.loc[0.4, "p_raw"] == 1 and out.loc[1.0, "p_holm"] == pytest.approx(2 * out.loc[1.0, "p_raw"])
    assert (out["n"] == 12).all()


def test_bootstrap_interval_contains_the_mean(rng):
    mean, lo, hi = bootstrap_ci(rng.normal(3, 1, 40))
    assert lo < mean < hi


@pytest.mark.slow
def test_bootstrap_coverage(rng):
    hits = 0
    for i in range(200):
        _, lo, hi = bootstrap_ci(rng.normal(0, 1, 40), n_boot=2000, seed=i)
        hits += lo <= 0 <= hi
    assert 0.88 <= hits / 200 <= 0.99
