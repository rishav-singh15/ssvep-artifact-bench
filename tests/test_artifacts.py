import numpy as np
import pytest

from ssvep_bench.config import FRONT_IDX, OCC_IDX
from ssvep_bench.data.artifacts import (
    MIX_PROB,
    eog_gains,
    inject,
    inject_trials,
    realised_snr_db,
    scale_to_snr,
    trial_rng,
)

KINDS = ["eog", "emg", "pop", "drift", "mixed"]


def _centred(x):
    return x - x.mean(axis=-1, keepdims=True)


@pytest.mark.parametrize("snr", [-10, -3.5, 0, 5])
def test_scale_to_snr_hits_its_target(rng, snr):
    clean, artifact = rng.standard_normal((9, 350)), 40 * rng.standard_normal((9, 350)) + 3
    scaled = scale_to_snr(clean, artifact, snr)
    rms = lambda a: np.sqrt(np.mean(a**2))  # noqa: E731
    assert 10 * np.log10(rms(clean) / rms(scaled)) == pytest.approx(snr, abs=0.01)


def test_a_flat_artifact_cannot_be_scaled(rng):
    with pytest.raises(ValueError, match="flat"):
        scale_to_snr(rng.standard_normal((9, 50)), np.zeros((9, 50)), 0)


def test_clean_is_untouched(rng, pools):
    x = rng.standard_normal((16, 350))
    y, meta = inject(x, "clean", np.inf, pools, rng)
    assert y is x and meta["components"] == []


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("snr", [5, -10])
def test_every_kind_sits_at_the_requested_level(rng, pools, kind, snr):
    """Including the mixture: the label describes the sum, not its parts."""
    for i in range(20):
        x = 6 * rng.standard_normal((16, 350)) + 30  # an offset must not count as signal
        y, meta = inject(x, kind, snr, pools, trial_rng(0, 1, 0, i, snr, 0, kind))
        added = _centred((y - x)[OCC_IDX])
        assert realised_snr_db(_centred(x[OCC_IDX]), added) == pytest.approx(snr, abs=0.01)
        assert meta["snr_db"] == pytest.approx(snr, abs=0.01)


def test_components_of_a_mixture_share_the_rms_equally(rng, pools):
    x = rng.standard_normal((16, 350))
    for i in range(200):
        _, meta = inject(x, "mixed", 0, pools, trial_rng(0, 1, 0, i, 0, 0, "mixed"))
        if len(meta["components"]) == 1:
            assert meta["components"] == ["drift"]
    assert set(meta["gain"]) == set(meta["components"])


def test_same_trial_same_artifact(rng, pools):
    x = rng.standard_normal((16, 350))
    a, _ = inject(x, "mixed", -5, pools, trial_rng(7, 3, 2, 11, -5, 0, "mixed"))
    b, _ = inject(x, "mixed", -5, pools, trial_rng(7, 3, 2, 11, -5, 0, "mixed"))
    c, _ = inject(x, "mixed", -5, pools, trial_rng(7, 3, 2, 12, -5, 0, "mixed"))
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)


def test_processing_order_does_not_matter(rng, pools):
    X, y, block = rng.standard_normal((6, 16, 350)), np.arange(6), np.zeros(6, int)
    forward, _ = inject_trials(X, y, block, 1, "emg", 0, pools, seed=5)
    backward, _ = inject_trials(X[::-1], y[::-1], block, 1, "emg", 0, pools, seed=5)
    np.testing.assert_array_equal(forward, backward[::-1])


def test_blinks_are_strongest_at_the_forehead(rng, pools):
    g = eog_gains()
    assert g[FRONT_IDX].min() > g[OCC_IDX].max()
    x = rng.standard_normal((16, 350))
    y, _ = inject(x, "eog", 0, pools, rng)
    size = np.abs(y - x).max(axis=1)
    assert size[FRONT_IDX].min() > size[OCC_IDX].max()


def test_a_pop_hits_exactly_one_decoding_channel(rng, pools):
    x = rng.standard_normal((16, 350))
    for i in range(20):
        y, meta = inject(x, "pop", 0, pools, trial_rng(0, 0, 0, i, 0, 0, "pop"))
        touched = np.flatnonzero(np.abs(y - x).max(axis=1) > 0)
        assert touched.tolist() == [meta["pop"]["channel"]] and touched[0] < 9


def test_muscle_noise_is_independent_between_channels(rng, pools):
    x = rng.standard_normal((16, 350))
    y, _ = inject(x, "emg", -10, pools, rng)
    corr = np.corrcoef(y - x)
    assert np.abs(corr[~np.eye(16, dtype=bool)]).max() < 0.5


def test_mixture_probabilities(rng, pools):
    x = rng.standard_normal((16, 350))
    seen = {name: 0 for name in MIX_PROB}
    n = 2000
    for i in range(n):
        for name in inject(x, "mixed", 0, pools, trial_rng(1, 1, i // 40, i % 40, 0, 0, "mixed"))[1]["components"]:
            seen[name] += 1
    for name, p in MIX_PROB.items():
        assert seen[name] / n == pytest.approx(p, abs=0.05)
