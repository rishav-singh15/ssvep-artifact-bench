import numpy as np
import pytest

from ssvep_bench.metrics import accuracy, itr_bits_per_min, wideband_snr_db


def test_accuracy():
    assert accuracy(np.array([1, 2, 3, 4]), np.array([1, 2, 0, 4])) == 0.75
    with pytest.raises(ValueError):
        accuracy(np.array([]), np.array([]))


def test_itr_known_values():
    assert itr_bits_per_min(1.0, 40, 1.0, 0.5) == pytest.approx(np.log2(40) * 60 / 1.5)
    p = 0.9
    bits = np.log2(40) + p * np.log2(p) + (1 - p) * np.log2((1 - p) / 39)
    assert itr_bits_per_min(p, 40, 1.0, 0.5) == pytest.approx(bits * 40)
    assert itr_bits_per_min(p, 40, 1.0, 0.5) == pytest.approx(172.98, abs=0.01)


def test_itr_is_zero_at_chance_and_below():
    assert itr_bits_per_min(1 / 40, 40, 0.2) == 0
    assert itr_bits_per_min(0.0, 40, 0.2) == 0
    assert itr_bits_per_min(0.03, 40, 0.2) > 0


def test_itr_grows_with_accuracy():
    values = [itr_bits_per_min(p, 40, 0.6) for p in np.linspace(1 / 40, 1, 30)]
    assert np.all(np.diff(values) > 0)


@pytest.mark.parametrize("f", [10.0, 8.2, 15.8])
def test_wideband_snr(f, rng):
    t = np.arange(250) / 250
    assert wideband_snr_db(np.sin(2 * np.pi * f * t), f) > 20
    assert wideband_snr_db(rng.standard_normal(250), f) < 0


def test_wideband_snr_equals_fft_definition_on_bin(rng):
    t = np.arange(250) / 250
    x = np.sin(2 * np.pi * 10 * t) + rng.standard_normal(250)
    P = np.abs(np.fft.rfft(x - x.mean())) ** 2
    P[-1] /= 2  # the Nyquist bin has no mirror image
    h = P[[10, 20, 30, 40, 50]].sum()
    assert wideband_snr_db(x, 10.0) == pytest.approx(10 * np.log10(h / (P.sum() - h)))
