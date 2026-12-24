"""TRCA and its ensemble version: decoding with a memory of this particular brain.

Where CCA assumes the response is a sum of sines, TRCA asks which mix of electrodes repeats best from trial to
trial, averages the training trials into a template, and compares new trials with that template. It is much
stronger, and it is the one that needs calibration.

Everything it learns from a set of trials is two sums per class: the summed trials, and the summed trial
covariances. `TRCAStats` keeps those two. Leaving out one block or one subject is then an addition over the
others, not a new pass over the data, which is what makes full leave-one-subject-out runs cheap here.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

from ..config import N_TARGETS
from ..preprocessing import fusion_weights
from .base import ScoreArgmax

_TINY = np.finfo(np.float64).tiny


def _centre(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    return X - X.mean(axis=-1, keepdims=True)


def leading_filters(S: np.ndarray, Q: np.ndarray, reg: float = 1e-6) -> np.ndarray:
    """Unit-norm w maximising (w'Sw)/(w'Qw), for stacks of symmetric matrices (..., Nc, Nc) -> (..., Nc).

    `reg` adds a sliver of the identity to Q. It decides nothing when Q is healthy and keeps the problem
    solvable when a denoiser has removed whole directions from the data.
    """
    Nc = Q.shape[-1]
    ridge = reg * np.trace(Q, axis1=-2, axis2=-1)[..., None, None] / Nc + _TINY
    L = np.linalg.cholesky(Q + ridge * np.eye(Nc))
    A = np.linalg.solve(L, S)  # L^-1 S
    A = np.linalg.solve(L, A.swapaxes(-1, -2))  # L^-1 S' L^-T
    _, V = np.linalg.eigh(0.5 * (A + A.swapaxes(-1, -2)))
    w = np.linalg.solve(L.swapaxes(-1, -2), V[..., -1:])[..., 0]
    return w / np.linalg.norm(w, axis=-1, keepdims=True)


def trca_filter(X: np.ndarray, reg: float = 1e-6) -> np.ndarray:
    """Spatial filter for one class in one sub-band. X: (Nt, Nc, Ns) trials -> (Nc,)."""
    X = _centre(X)
    U = X.sum(axis=0)
    Q = np.einsum("hct,hdt->cd", X, X)
    return leading_filters(U @ U.T - Q, Q, reg)


@dataclass
class TRCAStats:
    """All that TRCA needs to know about a set of trials."""

    total: np.ndarray  # (n_bands, K, Nc, Ns) sum of centred trials
    scatter: np.ndarray  # (n_bands, K, Nc, Nc) sum of X X'
    count: np.ndarray  # (K,) number of trials per class
    subjects: frozenset[int] = field(default_factory=frozenset)

    @classmethod
    def from_trials(cls, X: np.ndarray, y: np.ndarray, subjects: Iterable[int] = ()) -> TRCAStats:
        """X: (n_bands, n, Nc, Ns), y: (n,)."""
        X = _centre(X)
        B, _, Nc, Ns = X.shape
        total = np.zeros((B, N_TARGETS, Nc, Ns))
        scatter = np.zeros((B, N_TARGETS, Nc, Nc))
        count = np.zeros(N_TARGETS, dtype=int)
        for k in np.unique(y):
            Xk = X[:, y == k]
            total[:, k] = Xk.sum(axis=1)
            scatter[:, k] = np.einsum("bhct,bhdt->bcd", Xk, Xk, optimize=True)
            count[k] = Xk.shape[1]
        return cls(total, scatter, count, frozenset(int(s) for s in subjects))

    def __add__(self, other: TRCAStats) -> TRCAStats:
        return TRCAStats(
            self.total + other.total,
            self.scatter + other.scatter,
            self.count + other.count,
            self.subjects | other.subjects,
        )

    def without(self, other: TRCAStats) -> TRCAStats:
        """Take one subject's contribution back out of a pool that contains it."""
        if not other.subjects or not other.subjects <= self.subjects:
            raise ValueError(f"cannot remove subjects {sorted(other.subjects)} from pool {sorted(self.subjects)}")
        return TRCAStats(
            self.total - other.total,
            self.scatter - other.scatter,
            self.count - other.count,
            self.subjects - other.subjects,
        )


def _unit(Z: np.ndarray) -> np.ndarray:
    """Scale the last axis to unit length; an all-zero row stays zero instead of becoming NaN."""
    norm = np.linalg.norm(Z, axis=-1, keepdims=True)
    return np.divide(Z, norm, out=np.zeros_like(Z), where=norm > 0)


class TRCADecoder(ScoreArgmax):
    """TRCA with one filter per class, or with all 40 filters at once (`ensemble=True`)."""

    needs_training = True

    def __init__(self, ensemble: bool = False, reg: float = 1e-6) -> None:
        self.ensemble = ensemble
        self.reg = reg
        self.name = "etrca" if ensemble else "trca"
        self.filters: np.ndarray | None = None  # (n_bands, K, Nc)
        self.templates: np.ndarray | None = None  # (n_bands, K, Nc, Ns)

    def fit(self, X: np.ndarray, y: np.ndarray) -> TRCADecoder:
        """X: (n_bands, n, Nc, Ns) training trials, y: (n,). At least two trials per class are needed."""
        return self.fit_stats(TRCAStats.from_trials(X, y))

    def fit_stats(self, stats: TRCAStats) -> TRCADecoder:
        if (stats.count < 2).any():
            raise ValueError("TRCA looks for what repeats between trials, so every class needs at least two")
        S = stats.total @ stats.total.swapaxes(-1, -2) - stats.scatter
        self.filters = leading_filters(S, stats.scatter, self.reg)
        self.templates = stats.total / stats.count[None, :, None, None]
        return self

    def decision_scores(self, X: np.ndarray) -> np.ndarray:
        """X: (n_bands, n, Nc, Ns) -> (n, 40), correlations fused linearly over sub-bands."""
        if self.filters is None or self.templates is None:
            raise RuntimeError("call fit() first")
        X = _centre(X)
        weights = fusion_weights(X.shape[0])
        band_scores = self._ensemble_corr if self.ensemble else self._single_corr
        return sum(w * band_scores(X[b], self.filters[b], self.templates[b]) for b, w in enumerate(weights))

    @staticmethod
    def _single_corr(X: np.ndarray, W: np.ndarray, chi: np.ndarray) -> np.ndarray:
        """corr(w_k'X, w_k'chi_k). X: (n, Nc, Ns), W: (K, Nc), chi: (K, Nc, Ns) -> (n, K)."""
        test = _unit(W @ X)  # (n, K, Ns)
        ref = _unit(np.einsum("kc,kct->kt", W, chi))  # (K, Ns)
        return np.einsum("nkt,kt->nk", test, ref)

    @staticmethod
    def _ensemble_corr(X: np.ndarray, W: np.ndarray, chi: np.ndarray) -> np.ndarray:
        """corr(vec(W'X), vec(W'chi_k)) with all K filters stacked.

        The 40 filters only ever enter through G = sum_k w_k w_k', a 9x9 matrix: the inner product of two
        filtered signals is <R X, R chi> for any R with R'R = G. Projecting with R gives the same correlation
        from 9 rows instead of 40.
        """
        lam, V = np.linalg.eigh(W.T @ W)
        R = np.sqrt(np.clip(lam, 0.0, None))[:, None] * V.T
        test = _unit((R @ X).reshape(X.shape[0], -1))
        ref = _unit((R @ chi).reshape(chi.shape[0], -1))
        return test @ ref.T


class CrossSubjectETRCA(TRCADecoder):
    """Ensemble TRCA trained on other people, so the wearer calibrates nothing.

    The maths is identical. What is added is a refusal: it will not fit on data that includes the person it is
    about to be tested on.
    """

    def __init__(self, reg: float = 1e-6) -> None:
        super().__init__(ensemble=True, reg=reg)
        self.name = "xs_etrca"
        self.train_subjects: frozenset[int] = frozenset()

    @staticmethod
    def _check(train: Iterable[int], test_subject: int) -> frozenset[int]:
        train = frozenset(int(s) for s in train)
        if not train:
            raise ValueError("cross-subject training needs to know whose data it is given")
        if int(test_subject) in train:
            raise ValueError(f"leakage: test subject {test_subject} is among the training subjects")
        return train

    def fit(  # type: ignore[override]
        self, X: np.ndarray, y: np.ndarray, subjects: np.ndarray, test_subject: int
    ) -> CrossSubjectETRCA:
        """`subjects`: (n,) subject id of every training trial."""
        self._check(np.unique(subjects), test_subject)
        return self.fit_pool(TRCAStats.from_trials(X, y, np.unique(subjects)), test_subject)

    def fit_pool(self, stats: TRCAStats, test_subject: int) -> CrossSubjectETRCA:
        self.train_subjects = self._check(stats.subjects, test_subject)
        self.fit_stats(stats)
        return self


def leave_one_block_out_scores(
    X: np.ndarray, y: np.ndarray, block: np.ndarray, names: Iterable[str] = ("trca", "etrca"), reg: float = 1e-6
) -> dict[str, np.ndarray]:
    """Within-subject decoding: train on all blocks but one, score the one, rotate.

    X: (n_bands, n, Nc, Ns); y, block: (n,). Returns {name: (n, 40)}. This is the calibrated reference. It
    assumes the wearer has already sat through (blocks - 1) x 40 labelled trials.
    """
    names = tuple(names)
    X = _centre(X)
    blocks = np.unique(block)
    per_block = {b: TRCAStats.from_trials(X[:, block == b], y[block == b]) for b in blocks}
    out = {name: np.empty((X.shape[1], N_TARGETS)) for name in names}
    for held_out in blocks:
        rest = [per_block[b] for b in blocks if b != held_out]
        pooled = sum(rest[1:], start=rest[0])
        model = TRCADecoder(ensemble=False, reg=reg).fit_stats(pooled)
        test = block == held_out
        for name in names:
            model.ensemble = name == "etrca"  # the filters and templates are the same, only the use differs
            out[name][test] = model.decision_scores(X[:, test])
    return out
