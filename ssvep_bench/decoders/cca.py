"""CCA and FBCCA: decoding with nothing but sines.

Neither of these is trained. Each target frequency gets a small set of sines and cosines, and the score is how
well *some* mix of the nine electrodes can be made to look like *some* mix of those waves. The person wearing
the headset contributes no data beforehand, which is why these two carry the "calibration-free" side here.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from ..config import FREQS, FS
from ..preprocessing import fusion_weights
from .base import ScoreArgmax

N_HARMONICS = 5


def reference_signals(
    freqs: np.ndarray, Ns: int, fs: int = FS, n_harmonics: int = N_HARMONICS, phases: np.ndarray | None = None
) -> np.ndarray:
    """Sine and cosine pairs at each harmonic: (K, 2*n_harmonics, Ns).

    `phases` (radians, one per frequency) can stay None: a sine-cosine pair spans every phase already.
    """
    t = np.arange(Ns) / fs
    h = np.arange(1, n_harmonics + 1)
    phi = np.zeros(len(freqs)) if phases is None else np.asarray(phases)
    arg = 2 * np.pi * h[None, :, None] * np.asarray(freqs)[:, None, None] * t + h[None, :, None] * phi[:, None, None]
    out = np.empty((len(freqs), 2 * n_harmonics, Ns))
    out[:, 0::2] = np.sin(arg)
    out[:, 1::2] = np.cos(arg)
    return out


def _orthonormal_basis(A: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    """Orthonormal basis of the centred columns of A, shape (..., Ns, p) in and out.

    If a column adds nothing new (ICA can remove so many components that nine electrodes no longer hold nine
    independent signals), QR still returns a direction for it, made of rounding noise. CCA would then happily
    correlate that noise with a sine, so such columns are set to zero.
    """
    A = A - A.mean(axis=-2, keepdims=True)
    Q, R = np.linalg.qr(A)
    diag = np.abs(np.diagonal(R, axis1=-2, axis2=-1))
    keep = diag > tol * np.maximum(diag.max(axis=-1, keepdims=True), np.finfo(float).tiny)
    return Q * keep[..., None, :]


@lru_cache(maxsize=32)
def reference_bases(Ns: int, n_harmonics: int = N_HARMONICS) -> np.ndarray:
    """Orthonormal bases of the 40 reference sets for a window of Ns samples: (40, Ns, 2*n_harmonics)."""
    Y = reference_signals(FREQS, Ns, n_harmonics=n_harmonics)
    Q = _orthonormal_basis(Y.transpose(0, 2, 1))
    Q.setflags(write=False)
    return Q


def cca_max_corr(X: np.ndarray, Qy: np.ndarray) -> np.ndarray:
    """Largest canonical correlation of every trial with every target.

    X: (n, Nc, Ns) trials; Qy: (K, Ns, p) orthonormal reference bases. Returns (n, K).

    With orthonormal bases Qx and Qy, the canonical correlations are the singular values of M = Qx' Qy. The
    largest one is taken from the eigenvalues of the small matrix M M', which gives the same number as a full
    SVD to machine precision in about two thirds of the time.
    """
    K, Ns, p = Qy.shape
    n, Nc, _ = X.shape
    Qx = _orthonormal_basis(np.asarray(X, dtype=np.float64).transpose(0, 2, 1))
    M = Qx.transpose(0, 2, 1) @ Qy.transpose(1, 0, 2).reshape(Ns, K * p)
    M = M.reshape(n, Nc, K, p).transpose(0, 2, 1, 3)
    top = np.linalg.eigvalsh(M @ M.transpose(0, 1, 3, 2))[..., -1]
    return np.sqrt(np.clip(top, 0.0, 1.0))


def band_correlations(X: np.ndarray) -> np.ndarray:
    """CCA in every sub-band: (n_bands, n, Nc, Ns) -> (n_bands, n, 40)."""
    B, n, Nc, Ns = X.shape
    return cca_max_corr(X.reshape(B * n, Nc, Ns), reference_bases(Ns)).reshape(B, n, -1)


def fuse_fbcca(rho: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Weighted sum of squared correlations over sub-bands: (n_bands, n, K) -> (n, K)."""
    w = fusion_weights(rho.shape[0]) if weights is None else weights
    return np.tensordot(w, rho**2, axes=1)


class CCADecoder(ScoreArgmax):
    """Standard CCA on the widest sub-band (6-90 Hz)."""

    name = "cca"
    needs_training = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> CCADecoder:
        return self

    def decision_scores(self, X: np.ndarray) -> np.ndarray:
        return band_correlations(X[:1])[0]


class FBCCADecoder(ScoreArgmax):
    """CCA in five sub-bands, fused with fixed weights so that the harmonics get a say."""

    name = "fbcca"
    needs_training = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> FBCCADecoder:
        return self

    def decision_scores(self, X: np.ndarray) -> np.ndarray:
        return fuse_fbcca(band_correlations(X))
