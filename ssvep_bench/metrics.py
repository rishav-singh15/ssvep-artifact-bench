"""Accuracy, information transfer rate, and how loud the evoked response is."""

from __future__ import annotations

import numpy as np

from .config import FS, GAZE_S


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Share of trials whose predicted target is the true one. Both arrays have shape (n,)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError(f"need two equal, non-empty label arrays, got {y_true.shape} and {y_pred.shape}")
    return float(np.mean(y_true == y_pred))


def itr_bits_per_min(p: float, n_targets: int, t_window: float, t_gaze: float = GAZE_S) -> float:
    """Wolpaw information transfer rate in bits per minute.

    `t_gaze` is the time spent looking at the next target. It is part of every selection, so leaving it out
    makes short windows look far better than they are. At or below chance the formula turns upwards again (a
    decoder that is always wrong carries information, in theory), so anything at chance or worse counts as 0.
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"accuracy must be between 0 and 1, got {p}")
    if p <= 1.0 / n_targets:
        return 0.0
    bits = np.log2(n_targets)
    if p < 1.0:
        bits += p * np.log2(p) + (1.0 - p) * np.log2((1.0 - p) / (n_targets - 1))
    return float(bits * 60.0 / (t_window + t_gaze))


def wideband_snr_db(x: np.ndarray, f: float, fs: int = FS, n_harmonics: int = 5) -> float:
    """Power at `f` and its harmonics against all other power in one channel `x` of shape (Ns,), in dB.

    The harmonics are projected out at their exact frequencies, so 8.2 Hz works in a 1 s window whose FFT only
    has whole-hertz bins. When h*f does fall on a bin this equals the FFT definition.
    """
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    t = np.arange(x.size) / fs
    h = np.arange(1, n_harmonics + 1)
    h = h[h * f < fs / 2]
    coef = np.exp(-2j * np.pi * np.outer(h * f, t)) @ x / x.size
    harmonic = float(np.sum(2.0 * np.abs(coef) ** 2))
    rest = max(float(np.mean(x**2)) - harmonic, np.finfo(float).tiny)
    return float(10.0 * np.log10(harmonic / rest))
