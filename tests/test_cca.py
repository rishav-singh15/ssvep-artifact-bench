import time

import numpy as np
import pytest

from ssvep_bench.config import FREQS
from ssvep_bench.decoders.cca import (
    CCADecoder,
    FBCCADecoder,
    cca_max_corr,
    reference_bases,
    reference_signals,
)


def _reference_cca(X, Y):
    """Textbook CCA for one pair: singular values of the whitened cross-covariance."""
    X, Y = X - X.mean(1, keepdims=True), Y - Y.mean(1, keepdims=True)

    def inv_sqrt(C):
        lam, V = np.linalg.eigh(C)
        return V @ np.diag(lam**-0.5) @ V.T

    return np.linalg.svd(inv_sqrt(X @ X.T) @ X @ Y.T @ inv_sqrt(Y @ Y.T), compute_uv=False)[0]


def test_reference_layout():
    Y = reference_signals(np.array([10.0]), 250)
    t = np.arange(250) / 250
    assert Y.shape == (1, 10, 250)
    np.testing.assert_allclose(Y[0, 0], np.sin(2 * np.pi * 10 * t), atol=1e-12)
    np.testing.assert_allclose(Y[0, 3], np.cos(2 * np.pi * 20 * t), atol=1e-12)


def test_matches_textbook_cca(rng):
    X = rng.standard_normal((4, 9, 150)) + np.sin(2 * np.pi * 9 * np.arange(150) / 250)
    ours = cca_max_corr(X, reference_bases(150))
    Y = reference_signals(FREQS, 150)
    slow = np.array([[_reference_cca(x, y) for y in Y] for x in X])
    np.testing.assert_allclose(ours, slow, atol=1e-8)


def test_a_pure_sine_matches_its_own_target_only(sines):
    rho = cca_max_corr(sines[:1], reference_bases(250))[0]
    assert rho[0] == pytest.approx(1, abs=1e-6)
    assert rho[1] < 0.5  # 9 Hz, one full hertz away


@pytest.mark.parametrize("decoder", [CCADecoder(), FBCCADecoder()])
def test_all_40_targets_without_noise(sines, fb, decoder):
    # The bank passes these steady sines almost unchanged, so the raw trials can stand in for every band.
    X = np.stack([sines] * fb.n_bands)
    np.testing.assert_array_equal(decoder.predict(X), np.arange(40))


def test_a_shared_harmonic_is_a_tie_without_noise():
    """24 Hz is the second harmonic of 12 Hz and the third of 8 Hz, and CCA may use whichever mix fits best.

    Real trials break the tie, because the fundamental is much stronger than the rest. It is still the reason
    CCA confuses these two more often than their distance in hertz suggests.
    """
    t = np.arange(250) / 250
    x = np.stack([np.sin(2 * np.pi * 12 * t + p) + 0.5 * np.sin(2 * np.pi * 24 * t + 3 * p) for p in np.arange(9.0)])
    rho = cca_max_corr(x[None], reference_bases(250))[0]
    assert FREQS[0] == 8 and FREQS[4] == 12
    assert rho[4] == pytest.approx(1, abs=1e-6) and rho[0] == pytest.approx(1, abs=1e-6)


def test_missing_dimensions_do_not_create_correlation(rng):
    """After ICA has removed components, nine channels may carry fewer than nine signals."""
    basis = rng.standard_normal((3, 4, 250))
    X = np.einsum("nck,nkt->nct", rng.standard_normal((3, 9, 4)), basis)
    np.testing.assert_allclose(
        cca_max_corr(X, reference_bases(250)), cca_max_corr(basis, reference_bases(250)), atol=1e-8
    )
    assert np.all(cca_max_corr(np.zeros((2, 9, 250)), reference_bases(250)) == 0)


def test_channel_gains_do_not_matter(rng):
    """CCA re-solves its spatial filter on every trial, so rescaling an electrode changes nothing."""
    X = rng.standard_normal((2, 9, 200))
    gains = np.exp(rng.normal(size=(9, 1)))
    np.testing.assert_allclose(
        cca_max_corr(X, reference_bases(200)), cca_max_corr(gains * X, reference_bases(200)), atol=1e-9
    )


@pytest.mark.slow
def test_speed(rng):
    X = rng.standard_normal((5, 1000, 9, 250))
    FBCCADecoder().predict(X[:, :10])
    start = time.time()
    FBCCADecoder().predict(X)
    assert time.time() - start < 5
