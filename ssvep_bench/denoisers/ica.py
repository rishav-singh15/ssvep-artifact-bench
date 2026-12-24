"""ICA with rules instead of a person deciding which components to drop.

FastICA is fitted on all of the test subject's trials at once. It never sees a label, so this still counts as
calibration-free, but not as free: it needs a few minutes of recording from the wearer before it can start.

A component is dropped when it looks like one of three things:
  * an eye     - it follows the average of the frontal electrodes;
  * a muscle   - most of its power is above 30 Hz;
  * a pop      - its amplitude distribution has the long tails of a few sudden jumps (kurtosis above 10).
The thresholds were fixed before any result was seen, and they stay fixed.

The third rule turned out to misfire. Kurtosis is also high when some trials are simply noisier than others,
which is exactly what a session with occasional jaw clenching looks like, and then every component qualifies.
`ica` keeps the rule, because that was the plan. `ica_nopop` is the same decomposition without it. It was added
after seeing the first version fail, so read it as a diagnosis and not as a planned comparison.
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
from scipy import signal, stats

from ..config import FRONT_IDX, FS, OCC_IDX

log = logging.getLogger(__name__)


class ICADenoiser:
    def __init__(
        self,
        n_components: int = 16,
        hf_ratio_thr: float = 0.6,
        eog_corr_thr: float = 0.6,
        kurt_thr: float = 10.0,
        use_pop_rule: bool = True,
        seed: int = 0,
        max_samples: int = 120_000,
        max_iter: int = 500,
    ) -> None:
        self.name = "ica" if use_pop_rule else "ica_nopop"
        self.use_pop_rule = use_pop_rule
        self.n_components = n_components
        self.hf_ratio_thr = hf_ratio_thr
        self.eog_corr_thr = eog_corr_thr
        self.kurt_thr = kurt_thr
        self.seed = seed
        self.max_samples = max_samples
        self.max_iter = max_iter
        self.projection: np.ndarray | None = None  # (9, 16): raw channels in, cleaned decoding channels out
        self.info: dict = {}
        self._fit_state: dict = {}

    def fit(self, X_unlabelled: np.ndarray) -> ICADenoiser:
        """X_unlabelled: (n, 16, L). Learns the unmixing and decides which components go."""
        from sklearn.decomposition import FastICA
        from sklearn.exceptions import ConvergenceWarning

        X = np.asarray(X_unlabelled, dtype=np.float64)
        X = X - X.mean(axis=-1, keepdims=True)  # otherwise the joins between trials become steps
        n, C, L = X.shape
        flat = X.transpose(1, 0, 2).reshape(C, n * L)
        step = max(1, int(np.ceil(flat.shape[1] / self.max_samples)))
        # A dead or duplicated electrode leaves fewer independent signals than channels. Asking FastICA for more
        # components than there are signals makes it unmix rounding noise.
        power = np.linalg.eigvalsh(flat @ flat.T)
        n_components = min(self.n_components, int((power > 1e-10 * power[-1]).sum()))

        ica, converged = None, False
        for max_iter in (self.max_iter, 2 * self.max_iter):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                ica = FastICA(n_components, whiten="unit-variance", max_iter=max_iter, random_state=self.seed).fit(
                    flat[:, ::step].T
                )
            converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
            if converged:
                break

        if not converged:
            log.warning("ICA did not converge in %d iterations; nothing is rejected", 2 * self.max_iter)
        self._fit_state = {
            "unmixing": ica.components_,
            "mixing": ica.mixing_,
            "flags": self._judge((ica.components_ @ flat).reshape(n_components, n, L), X[:, FRONT_IDX].mean(axis=1)),
            "converged": converged,
            "n_iter": int(ica.n_iter_),
        }
        return self._apply_rules()

    def _apply_rules(self) -> ICADenoiser:
        state, flags = self._fit_state, self._fit_state["flags"]
        drop = flags["ocular"] | flags["muscle"]
        if self.use_pop_rule:
            drop = drop | flags["pop"]
        if not state["converged"]:
            drop = np.zeros_like(drop)
        self.projection = (state["mixing"][:, ~drop] @ state["unmixing"][~drop])[OCC_IDX]
        self.info = {
            "converged": state["converged"],
            "n_iter": state["n_iter"],
            "n_rejected": int(drop.sum()),
            **{f"n_{k}": int(v.sum()) for k, v in flags.items()},
        }
        return self

    def with_pop_rule(self, use: bool) -> ICADenoiser:
        """The same decomposition judged by a different set of rules, without fitting twice."""
        other = ICADenoiser(self.n_components, self.hf_ratio_thr, self.eog_corr_thr, self.kurt_thr, use, self.seed)
        other._fit_state = self._fit_state
        return other._apply_rules()

    def _judge(self, sources: np.ndarray, frontal: np.ndarray) -> dict[str, np.ndarray]:
        """sources: (n_comp, n, L); frontal: (n, L), the average of the frontal electrodes."""
        flat = sources.reshape(len(sources), -1)
        corr = np.array([np.corrcoef(s, frontal.ravel())[0, 1] for s in flat])
        f, P = signal.welch(sources, fs=FS, nperseg=FS, axis=-1)
        P = P.mean(axis=1)
        high = P[:, (f >= 30) & (f <= 90)].sum(axis=1) / P[:, (f >= 1) & (f <= 90)].sum(axis=1)
        return {
            "ocular": np.abs(corr) > self.eog_corr_thr,
            "muscle": high > self.hf_ratio_thr,
            "pop": stats.kurtosis(flat, axis=1) > self.kurt_thr,
        }

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.projection is None:
            raise RuntimeError("call fit() first")
        X = np.asarray(X, dtype=np.float64)
        return self.projection @ (X - X.mean(axis=-1, keepdims=True))
