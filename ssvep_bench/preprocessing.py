"""The filter bank every decoder shares, and the cropping that has to happen after it.

Order matters more than anything else in this file. A band-pass filter rings at the edges of whatever it is
given, and at a 0.2 s decision window the edges are most of the signal. So each trial is filtered as a 1.4 s
piece and the decision window is cut out of the middle afterwards.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

from .config import FS, LONG_LEN, LONG_START, PAD

# (passband low, stopband low) in Hz. All bands share a 90 Hz passband edge and a 100 Hz stopband edge. These
# are the first five bands of the public TRCA reference code.
_LOW_EDGES: tuple[tuple[float, float], ...] = ((6, 4), (14, 10), (22, 16), (30, 24), (38, 32))
_HIGH_EDGE: tuple[float, float] = (90, 100)


@dataclass(frozen=True)
class FilterBank:
    """Second-order sections and fusion weight of each sub-band."""

    sos: tuple[np.ndarray, ...]
    weights: np.ndarray  # (n_bands,), n^-1.25 + 0.25: higher sub-bands count for less

    @property
    def n_bands(self) -> int:
        return len(self.sos)


def fusion_weights(n_bands: int, a: float = 1.25, b: float = 0.25) -> np.ndarray:
    """w(n) = n^-a + b for n = 1..n_bands, from the FBCCA paper."""
    n = np.arange(1, n_bands + 1, dtype=np.float64)
    return n**-a + b


def design_filter_bank(fs: int = FS, n_bands: int = 5) -> FilterBank:
    """Chebyshev type I band-pass filters, one per sub-band."""
    nyq = fs / 2
    sos = []
    for low_pass, low_stop in _LOW_EDGES[:n_bands]:
        wp = (low_pass / nyq, _HIGH_EDGE[0] / nyq)
        ws = (low_stop / nyq, _HIGH_EDGE[1] / nyq)
        order, wn = signal.cheb1ord(wp, ws, gpass=3, gstop=40)
        sos.append(signal.cheby1(order, 0.5, wn, btype="bandpass", output="sos"))
    return FilterBank(tuple(sos), fusion_weights(len(sos)))


def apply_filter_bank(x: np.ndarray, fb: FilterBank) -> np.ndarray:
    """Zero-phase filtering: (..., Nc, L) -> (n_bands, ..., Nc, L)."""
    x = np.asarray(x, dtype=np.float64)
    return np.stack([signal.sosfiltfilt(sos, x, axis=-1) for sos in fb.sos])


def long_segment(trial: np.ndarray) -> np.ndarray:
    """Cut samples [110, 460) out of (..., 1500): 0.2 s of padding, the 1 s of interest, 0.2 s of padding.

    The decision window starts at index 50 of the result, which is 0.14 s after the flicker began.
    """
    return trial[..., LONG_START : LONG_START + LONG_LEN]


def crop_window(x_long: np.ndarray, T: float, fs: int = FS, start: int = PAD) -> np.ndarray:
    """The first `T` seconds of the decision window: (..., L) -> (..., round(T*fs))."""
    stop = start + round(T * fs)
    if stop > x_long.shape[-1]:
        raise ValueError(f"a {T} s window does not fit in {x_long.shape[-1]} samples from index {start}")
    return x_long[..., start:stop]
