"""What the runner expects from a decoder."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Decoder(Protocol):
    """Turns filtered trials into one score per target."""

    name: str
    needs_training: bool

    def fit(self, X: np.ndarray, y: np.ndarray) -> Decoder:
        """X: (n_bands, n, 9, Ns) filter-banked trials, y: (n,) target indices. No-op if nothing is learned."""

    def decision_scores(self, X: np.ndarray) -> np.ndarray:
        """X: (n_bands, n, 9, Ns) -> (n, 40). Higher means more likely."""

    def predict(self, X: np.ndarray) -> np.ndarray:
        """X: (n_bands, n, 9, Ns) -> (n,) index of the best-scoring target."""


class ScoreArgmax:
    """`predict` in terms of `decision_scores`, shared by every decoder here."""

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.decision_scores(X).argmax(axis=1)  # type: ignore[attr-defined]
