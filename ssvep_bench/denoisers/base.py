"""What the runner expects from a denoiser."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from ..config import OCC_IDX


@runtime_checkable
class Denoiser(Protocol):
    """Takes the 16 recorded channels, returns the nine that get decoded.

    There is no label argument anywhere in this interface, and that is the point: a denoiser that knew which
    target the person was looking at would no longer be calibration-free.
    """

    name: str

    def fit(self, X_unlabelled: np.ndarray) -> Denoiser:
        """X_unlabelled: (n, 16, L) raw noisy trials of the test subject."""

    def transform(self, X: np.ndarray) -> np.ndarray:
        """(n, 16, L) -> (n, 9, L)."""


class NoDenoiser:
    """The control: hand the nine decoding channels straight to the filter bank."""

    name = "none"

    def fit(self, X_unlabelled: np.ndarray) -> NoDenoiser:
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return X[:, OCC_IDX]
