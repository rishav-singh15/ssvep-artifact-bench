"""A compact CNN in the EEGNet family, trained only on people it will not be tested on.

It is the "just learn it" entry in the comparison: temporal filters, then one spatial filter per temporal
filter, then a small separable convolution. Needs torch; everything else in the package works without it.
"""

from __future__ import annotations

import copy
import logging

import numpy as np

from ..config import FS, N_OCC, N_TARGETS
from .base import ScoreArgmax

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - exercised on machines without torch
    torch = None
    nn = None

log = logging.getLogger(__name__)


def build_cnn(n_samples: int, n_channels: int = N_OCC, n_classes: int = N_TARGETS):
    """The network of the protocol, for windows of `n_samples`. Input (batch, 1, channels, samples)."""
    if nn is None:
        raise ImportError("the CNN decoder needs torch")
    return nn.Sequential(
        nn.Conv2d(1, 16, (1, 64), padding="same", bias=False),
        nn.BatchNorm2d(16),
        nn.Conv2d(16, 32, (n_channels, 1), groups=16, bias=False),
        nn.BatchNorm2d(32),
        nn.ELU(),
        nn.AvgPool2d((1, 4)),
        nn.Dropout(0.5),
        nn.Conv2d(32, 32, (1, 16), padding="same", groups=32, bias=False),
        nn.Conv2d(32, 32, 1, bias=False),
        nn.BatchNorm2d(32),
        nn.ELU(),
        nn.AvgPool2d((1, 8)),
        nn.Dropout(0.5),
        nn.Flatten(),
        nn.Linear(32 * (n_samples // 4 // 8), n_classes),
    )


class CNNDecoder(ScoreArgmax):
    name = "cnn"
    needs_training = True

    def __init__(
        self,
        T: float,
        epochs: int = 30,
        batch_size: int = 64,
        lr: float = 1e-3,
        seed: int = 0,
        patience: int = 5,
        threads: int = 2,
        device: str = "cpu",
    ) -> None:
        self.T, self.epochs, self.batch_size, self.lr = T, epochs, batch_size, lr
        self.seed, self.patience, self.threads, self.device = seed, patience, threads, device
        self.net = None
        self.history: list[dict[str, float]] = []

    @staticmethod
    def _prepare(X: np.ndarray):
        """Sub-band 1 only, z-scored per trial and channel. Accepts (n_bands, n, 9, Ns) or (n, 9, Ns)."""
        X = np.asarray(X[0] if X.ndim == 4 else X, dtype=np.float64)
        X = X - X.mean(axis=-1, keepdims=True)
        X = X / np.maximum(X.std(axis=-1, keepdims=True), 1e-12)
        return torch.from_numpy(X.astype(np.float32))[:, None]

    def fit(
        self, X: np.ndarray, y: np.ndarray, X_val: np.ndarray | None = None, y_val: np.ndarray | None = None
    ) -> CNNDecoder:
        """Train with Adam and cross-entropy; stop when the validation loss has not improved for a while."""
        torch.set_num_threads(self.threads)
        torch.manual_seed(self.seed)
        x, t = self._prepare(X), torch.from_numpy(np.asarray(y, dtype=np.int64))
        val = None if X_val is None else (self._prepare(X_val), torch.from_numpy(np.asarray(y_val, dtype=np.int64)))
        self.net = build_cnn(round(self.T * FS)).to(self.device)
        optimiser = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        loss_fn = nn.CrossEntropyLoss()
        best, best_state, waited, self.history = np.inf, None, 0, []
        for epoch in range(self.epochs):
            self.net.train()
            total = 0.0
            for idx in torch.randperm(len(x)).split(self.batch_size):
                optimiser.zero_grad(set_to_none=True)
                loss = loss_fn(self.net(x[idx]), t[idx])
                loss.backward()
                optimiser.step()
                total += float(loss.detach()) * len(idx)
            row = {"epoch": epoch + 1, "train_loss": total / len(x)}
            if val is not None:
                logits = self._logits(val[0])
                row["val_loss"] = float(loss_fn(logits, val[1]))
                row["val_accuracy"] = float((logits.argmax(1) == val[1]).float().mean())
                if row["val_loss"] < best - 1e-4:
                    best, waited, best_state = row["val_loss"], 0, copy.deepcopy(self.net.state_dict())
                else:
                    waited += 1
            self.history.append(row)
            if waited >= self.patience:
                break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.net.eval()
        return self

    def _logits(self, x):
        self.net.eval()
        with torch.no_grad():
            return torch.cat([self.net(b) for b in x.split(512)])

    def decision_scores(self, X: np.ndarray) -> np.ndarray:
        """Log-probabilities, (n, 40)."""
        if self.net is None:
            raise RuntimeError("call fit() or load() first")
        return torch.log_softmax(self._logits(self._prepare(X)), dim=1).numpy()

    def save(self, path) -> None:
        torch.save(self.net.state_dict(), path)

    def load(self, path) -> CNNDecoder:
        self.net = build_cnn(round(self.T * FS))
        self.net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.net.eval()
        return self
