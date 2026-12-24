import numpy as np
import pytest

from ssvep_bench.config import FS
from ssvep_bench.preprocessing import apply_filter_bank, crop_window, fusion_weights, long_segment


def _gain(fb, band, f):
    """Amplitude of a long sine after the zero-phase filter, away from the edges."""
    t = np.arange(4 * FS) / FS
    y = apply_filter_bank(np.sin(2 * np.pi * f * t)[None], fb)[band, 0]
    return np.sqrt(2) * y[FS:-FS].std()


def test_bands(fb):
    assert fb.n_bands == 5
    assert _gain(fb, 0, 10) > 0.9
    assert _gain(fb, 0, 2) < 0.1
    assert _gain(fb, 4, 20) < 0.1
    assert _gain(fb, 4, 50) > 0.85


def test_weights():
    w = fusion_weights(5)
    assert w[0] == 1.25 and np.all(np.diff(w) < 0) and w[-1] > 0.25


def test_crop_lengths():
    x = np.zeros((2, 350))
    for T in (0.2, 0.4, 0.6, 0.8, 1.0):
        assert crop_window(x, T).shape == (2, round(T * FS))
    with pytest.raises(ValueError):
        crop_window(x, 1.3)


def test_window_starts_after_the_visual_latency():
    trial = np.arange(1500)
    assert crop_window(long_segment(trial), 0.2)[0] == 160  # 0.5 s before onset + 0.14 s of latency


def test_no_delay(fb):
    t = np.arange(350) / FS
    x = np.sin(2 * np.pi * 12 * t)
    y = apply_filter_bank(x[None], fb)[0, 0]
    lags = np.arange(-10, 11)
    mid = slice(50, 300)
    corr = [np.corrcoef(x[mid], np.roll(y, -k)[mid])[0, 1] for k in lags]
    assert abs(lags[int(np.argmax(corr))]) <= 1


def test_filtering_before_cropping_is_not_the_same_as_after(fb, rng):
    """The reason long_segment exists: at 0.2 s the edges of a filter are most of the signal."""
    x = np.cumsum(rng.standard_normal((1, 350)), axis=1)
    right = crop_window(apply_filter_bank(x, fb), 0.4)[0]
    wrong = apply_filter_bank(crop_window(x, 0.4), fb)[0]
    assert np.abs(right - wrong).max() > 0.1 * np.abs(right).max()
