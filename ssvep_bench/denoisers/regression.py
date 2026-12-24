"""Regress the forehead out of the back of the head.

The benchmark has no eye channels, so five frontal electrodes stand in for them. Whatever part of the occipital
signal can be written as a mix of those five is treated as blink and subtracted. No labels, no training, a few
microseconds per trial.

The catch is in the word "whatever". Frontal electrodes also pick up brain activity, some of it shared with
visual cortex, and that part is subtracted too.
"""

from __future__ import annotations

import numpy as np

from ..config import FRONT_IDX, OCC_IDX


class RegressionDenoiser:
    name = "regression"

    def __init__(self, eps: float = 1e-3) -> None:
        self.eps = eps

    def fit(self, X_unlabelled: np.ndarray) -> RegressionDenoiser:
        return self  # the regression is solved afresh inside every trial

    def transform(self, X: np.ndarray) -> np.ndarray:
        """X_occ - B X_front with B = X_occ X_front' (X_front X_front' + ridge)^-1, per trial."""
        X = np.asarray(X, dtype=np.float64)
        Xo, Xr = X[:, OCC_IDX], X[:, FRONT_IDX]
        Xr = Xr - Xr.mean(axis=-1, keepdims=True)
        centred = Xo - Xo.mean(axis=-1, keepdims=True)
        gram = Xr @ Xr.swapaxes(1, 2)
        n_ref = gram.shape[-1]
        ridge = self.eps * np.trace(gram, axis1=1, axis2=2) / n_ref
        gram = gram + ridge[:, None, None] * np.eye(n_ref)
        B = np.linalg.solve(gram, Xr @ centred.swapaxes(1, 2)).swapaxes(1, 2)
        return Xo - B @ Xr
