"""A small network that has seen a lot of noise, and tries to give the signal back.

One electrode in, one electrode out: a 1-D U-Net takes 2 s of a noisy channel and predicts the clean version.
It is trained two ways, and the comparison between them is the interesting part.

  * ld_edn       learned on EEGdenoiseNet alone. It has never seen a flicker response, a pop or a drift. This is
                 what you get when you take a generic denoiser off the shelf.
  * ld_indomain  learned on this dataset, from the subjects outside the test fold, with artifacts from the same
                 generator that the test uses (but different blink and muscle segments).

Without torch, a scikit-learn MLP takes the network's place under the name LD-MLP.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from ..config import FS, LONG_LEN, OCC_IDX
from ..data.artifacts import ArtifactPools, inject, snr_gain

log = logging.getLogger(__name__)

NET_LEN = 500  # samples the network sees
_SIDE = (NET_LEN - LONG_LEN) // 2
MLP_LEN = 250
Sampler = Callable[[int, np.random.Generator], tuple[np.ndarray, np.ndarray]]


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


# --------------------------------------------------------------------------------------------------
# The network
# --------------------------------------------------------------------------------------------------
def build_unet():
    """U-Net of depth 2 for signals of shape (batch, 1, 500). About 82k parameters.

    Skips are added, not concatenated, and the way up has one convolution per level instead of two. That keeps
    the decoder light: training happens on a laptop-class CPU, and the point here is to test an idea, not to
    find the best network.
    """
    import torch
    from torch import nn

    def conv(a: int, b: int) -> nn.Module:
        return nn.Sequential(nn.Conv1d(a, b, 7, padding=3), nn.ReLU(inplace=True))

    class UNet1d(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.down1 = nn.Sequential(conv(1, 32), conv(32, 32))
            self.down2 = nn.Sequential(conv(32, 64), conv(64, 64))
            self.pool = nn.MaxPool1d(2)
            self.up2 = nn.ConvTranspose1d(64, 64, 2, stride=2)
            self.dec2 = conv(64, 32)
            self.up1 = nn.ConvTranspose1d(32, 32, 2, stride=2)
            self.dec1 = conv(32, 32)
            self.out = nn.Conv1d(32, 1, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            a = self.down1(x)
            b = self.down2(self.pool(a))
            z = self.dec2(self.up2(self.pool(b)) + b)
            return self.out(self.dec1(self.up1(z) + a))

    return UNet1d()


def _standardise(noisy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard deviation of every row, for z-scoring and for undoing it."""
    mean = noisy.mean(axis=-1, keepdims=True)
    std = noisy.std(axis=-1, keepdims=True)
    return mean, np.maximum(std, 1e-8)


def pad_segment(x: np.ndarray) -> np.ndarray:
    """(..., 350) -> (..., 500) by reflection, so that the network sees no artificial edge."""
    widths = [(0, 0)] * (x.ndim - 1) + [(_SIDE, NET_LEN - x.shape[-1] - _SIDE)]
    return np.pad(x, widths, mode="reflect")


# --------------------------------------------------------------------------------------------------
# Training pairs
# --------------------------------------------------------------------------------------------------
def edn_sampler(pools: ArtifactPools, snr_range: tuple[float, float] = (-7.0, 2.0)) -> Sampler:
    """EEGdenoiseNet's own recipe: clean EEG plus one blink or one muscle segment, single channel."""
    if pools.eeg_clean is None:
        raise ValueError("this pool has no clean EEG to train on")

    def draw(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        clean = pools.eeg_clean[rng.integers(len(pools.eeg_clean), size=n)].astype(np.float64)
        clean -= clean.mean(axis=1, keepdims=True)
        noisy = np.empty_like(clean)
        for i in range(n):
            pool = pools.eog if rng.uniform() < 0.5 else pools.emg
            a = pool[rng.integers(len(pool))].astype(np.float64)
            a -= a.mean()
            noisy[i] = clean[i] + snr_gain(clean[i], a, rng.uniform(*snr_range)) * a
        return noisy, clean

    return draw


def indomain_sampler(
    trials: np.ndarray, pools: ArtifactPools, snr_range: tuple[float, float] = (-10.0, 5.0), per_trial: int = 3
) -> Sampler:
    """Benchmark trials of the training subjects, treated as clean, plus the headline artifact mixture.

    trials: (n_trials, 16, 350). Each draw takes a trial, injects a fresh mixture into all 16 channels and keeps
    `per_trial` of the nine decoding channels.
    """

    def draw(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        n_trials = int(np.ceil(n / per_trial))
        order = rng.permutation(len(trials)) if n_trials <= len(trials) else rng.integers(len(trials), size=n_trials)
        noisy, clean = [], []
        for i in order[:n_trials]:
            x = trials[i].astype(np.float64)
            y, _ = inject(x, "mixed", rng.uniform(*snr_range), pools, rng)
            pick = rng.choice(9, size=per_trial, replace=False)
            clean.append(x[OCC_IDX][pick])
            noisy.append(y[OCC_IDX][pick])
        return pad_segment(np.concatenate(noisy)[:n]), pad_segment(np.concatenate(clean)[:n])

    return draw


def _normalise_pair(noisy: np.ndarray, clean: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """z-score the input, and put the target on the same scale but around its own mean.

    The constant offset of a drifting electrode says nothing about the brain and cannot be predicted, so the
    network is not asked for it. No decoder sees offsets either: every filter starts at 6 Hz.
    """
    mean, std = _standardise(noisy)
    target = (clean - clean.mean(axis=-1, keepdims=True)) / std
    return ((noisy - mean) / std).astype(np.float32), target.astype(np.float32)


# --------------------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------------------
def train_unet(
    sampler: Sampler,
    val_sampler: Sampler,
    n_segments: int,
    epochs: int = 15,
    batch_size: int = 128,
    lr: float = 1e-3,
    seed: int = 0,
    n_val: int = 2048,
    threads: int = 2,
    use_bf16: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Fit the U-Net and return it with a training record.

    The loss is the squared error in time plus a tenth of the squared error of the log spectrogram. Plain
    squared error is happy to smooth small, narrow peaks away, and small narrow peaks are the whole signal here.
    """
    import torch

    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng([seed, 5])
    x, t = (torch.from_numpy(a)[:, None] for a in _normalise_pair(*sampler(n_segments, rng)))
    xv, tv = (torch.from_numpy(a)[:, None] for a in _normalise_pair(*val_sampler(n_val, rng)))

    net = build_unet()
    optimiser = torch.optim.Adam(net.parameters(), lr=lr)
    window = torch.hann_window(128)

    def log_spec(s: torch.Tensor) -> torch.Tensor:
        z = torch.stft(s[:, 0].float(), n_fft=128, hop_length=32, window=window, return_complex=True)
        return torch.log(z.abs() + 1e-2)

    def loss_fn(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = pred.float()
        return (pred - target).square().mean() + 0.1 * (log_spec(pred) - log_spec(target)).square().mean()

    def evaluate() -> tuple[float, float]:
        net.eval()
        with torch.no_grad():
            pred = torch.cat([net(xb) for xb in xv.split(512)])
            result = float(loss_fn(pred, tv)), float((pred - tv).square().mean())
        net.train()
        return result

    history, start = [], time.time()
    do_nothing_mse, silent_mse = float((xv - tv).square().mean()), float(tv.square().mean())
    for epoch in range(epochs):
        order = torch.randperm(len(x))
        running = 0.0
        for idx in order.split(batch_size):
            optimiser.zero_grad(set_to_none=True)
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=use_bf16):
                pred = net(x[idx])
            loss = loss_fn(pred, t[idx])
            loss.backward()
            optimiser.step()
            running += float(loss.detach()) * len(idx)
        val_loss, val_mse = evaluate()
        history.append({"epoch": epoch + 1, "train_loss": running / len(x), "val_loss": val_loss, "val_mse": val_mse})
        log.info(
            "epoch %2d  train %.4f  val %.4f  (%.0f s)", epoch + 1, running / len(x), val_loss, time.time() - start
        )
    record = {
        "n_parameters": sum(p.numel() for p in net.parameters()),
        "n_segments": int(len(x)),
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "seed": seed,
        "val_mse_if_nothing_is_done": do_nothing_mse,
        "val_mse_if_output_is_zero": silent_mse,
        "train_seconds": round(time.time() - start, 1),
        "history": history,
    }
    return net.eval(), record


def train_mlp(sampler: Sampler, n_segments: int, seed: int = 0, max_iter: int = 15) -> dict[str, np.ndarray]:
    """The fallback: a plain MLP on 1 s pieces. Returned as bare weight arrays, so no pickle is ever loaded."""
    from sklearn.neural_network import MLPRegressor

    rng = np.random.default_rng([seed, 6])
    noisy, clean = sampler(n_segments, rng)
    start = rng.integers(0, noisy.shape[1] - MLP_LEN + 1)
    x, t = _normalise_pair(noisy[:, start : start + MLP_LEN], clean[:, start : start + MLP_LEN])
    mlp = MLPRegressor(hidden_layer_sizes=(256, 128, 256), max_iter=max_iter, random_state=seed).fit(x, t)
    weights = {f"W{i}": w.astype(np.float32) for i, w in enumerate(mlp.coefs_)}
    return weights | {f"b{i}": b.astype(np.float32) for i, b in enumerate(mlp.intercepts_)}


def save_model(path: Path, model: Any, record: dict[str, Any]) -> None:
    """Weights plus a JSON sidecar that says whose data went in. The runner refuses a model without one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(model, dict):
        np.savez(path, **model)
    else:
        import torch

        torch.save(model.state_dict(), path)
    path.with_suffix(".json").write_text(json.dumps(record, indent=1), encoding="utf-8")


# --------------------------------------------------------------------------------------------------
# Inference
# --------------------------------------------------------------------------------------------------
class LearnedDenoiser:
    """Applies a trained network channel by channel."""

    def __init__(self, weights_path: str | Path, variant: str = "ld_indomain", batch_size: int = 256) -> None:
        self.weights_path = Path(weights_path)
        self.name = variant
        self.batch_size = batch_size
        sidecar = self.weights_path.with_suffix(".json")
        if not sidecar.is_file():
            raise FileNotFoundError(f"{sidecar} is missing, so there is no record of who this model was trained on")
        self.record: dict[str, Any] = json.loads(sidecar.read_text(encoding="utf-8"))
        self.backend = "mlp" if self.weights_path.suffix == ".npz" else "unet"
        if self.backend == "mlp":
            with np.load(self.weights_path) as z:
                self._mlp = {k: z[k] for k in z.files}
        else:
            import torch

            self._net = build_unet()
            self._net.load_state_dict(torch.load(self.weights_path, map_location="cpu", weights_only=True))
            self._net.eval()

    @property
    def train_subjects(self) -> list[int]:
        return list(self.record["train_subjects"])

    def fit(self, X_unlabelled: np.ndarray) -> LearnedDenoiser:
        return self  # trained beforehand, on other people

    def transform(self, X: np.ndarray) -> np.ndarray:
        """(n, 16, L) -> (n, 9, L). The original scale is put back afterwards; the offset is not."""
        x = np.asarray(X, dtype=np.float64)[:, OCC_IDX]
        n, C, L = x.shape
        flat = x.reshape(n * C, L)
        out = self._run_mlp(flat) if self.backend == "mlp" else self._run_unet(flat)
        return out.reshape(n, C, L)

    def _run_unet(self, flat: np.ndarray) -> np.ndarray:
        import torch

        padded = pad_segment(flat)
        mean, std = _standardise(padded)
        z = torch.from_numpy(((padded - mean) / std).astype(np.float32))[:, None]
        with torch.no_grad():
            pred = torch.cat([self._net(b) for b in z.split(self.batch_size)])[:, 0].numpy()
        return (pred * std)[:, _SIDE : _SIDE + flat.shape[1]]

    def _run_mlp(self, flat: np.ndarray) -> np.ndarray:
        """Two overlapping 1 s windows, cross-faded where they meet."""
        L = flat.shape[1]
        out, weight = np.zeros_like(flat), np.zeros(L)
        ramp = np.minimum(np.arange(1, MLP_LEN + 1), np.arange(MLP_LEN, 0, -1)).astype(np.float64)
        for start in sorted({0, L - MLP_LEN}):
            piece = flat[:, start : start + MLP_LEN]
            mean, std = _standardise(piece)
            h = (piece - mean) / std
            n_layers = len(self._mlp) // 2
            for i in range(n_layers):
                h = h @ self._mlp[f"W{i}"] + self._mlp[f"b{i}"]
                if i < n_layers - 1:
                    h = np.maximum(h, 0.0)
            out[:, start : start + MLP_LEN] += h * std * ramp
            weight[start : start + MLP_LEN] += ramp
        return out / weight


def find_model(variant: str, test_subject: int, models_dir: Path) -> Path | None:
    """The weights to use for one test subject, or None if they have not been trained.

    ld_edn is one model for everybody. ld_indomain has one model per fold, and the right one is the model whose
    sidecar lists this subject as held out.
    """
    for sidecar in sorted(Path(models_dir).glob(f"{variant}*.json")):
        record = json.loads(sidecar.read_text(encoding="utf-8"))
        weights = next((p for s in (".pt", ".npz") if (p := sidecar.with_suffix(s)).is_file()), None)
        if weights and (variant == "ld_edn" or test_subject in record.get("test_subjects", [])):
            return weights
    return None


def assert_no_leakage(model: LearnedDenoiser, test_subject: int) -> None:
    """Stop the run if the denoiser was trained on the person it is about to clean."""
    if test_subject in model.train_subjects:
        raise RuntimeError(f"leakage: {model.weights_path.name} was trained on test subject {test_subject}")


__all__ = [
    "FS",
    "LearnedDenoiser",
    "assert_no_leakage",
    "build_unet",
    "edn_sampler",
    "find_model",
    "indomain_sampler",
    "pad_segment",
    "save_model",
    "torch_available",
    "train_mlp",
    "train_unet",
]
