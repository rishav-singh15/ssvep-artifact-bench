"""Artifacts: where they come from, and how they are added to clean EEG at a chosen level.

Blinks and muscle activity are real recordings from EEGdenoiseNet. Electrode pops and slow drift are drawn from
formulas, because no public pool of them exists. All of it is simulated in the sense that matters: the artifact
is added on top of a wet-electrode recording that did not contain it.

The level is an SNR in EEGdenoiseNet's convention,

    SNR_dB = 10 * log10( RMS(eeg) / RMS(artifact) ),

which uses a ratio of RMS values, not of powers. At -5 dB the artifact is 3.2 times as large as the EEG. In the
power convention most people carry in their heads, the same mixture would be called -10 dB.

RMS values are taken over the nine decoding channels of the 1.4 s segment, after removing each channel's mean,
so a constant offset (which no decoder sees) does not count as signal or as artifact.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy import signal

from ..config import ARTIFACT_KINDS, CH_POSITIONS, FS, KEEP_NAMES, N_OCC, OCC_IDX

log = logging.getLogger(__name__)

SEG_LEN = 500  # 2 s at 250 Hz
KIND_ID: dict[str, int] = {kind: i for i, kind in enumerate(ARTIFACT_KINDS)}
MIX_PROB: dict[str, float] = {"eog": 0.5, "emg": 0.7, "pop": 0.2, "drift": 1.0}
L_EOG = 0.5  # how fast a blink fades with distance from the forehead, in unit-sphere radians
_POOL_FILES = {"eog": "EOG_all_epochs.npy", "emg": "EMG_all_epochs.npy", "eeg_clean": "EEG_all_epochs.npy"}
_SPLIT_EDGES = {"train": (0.0, 0.70), "val": (0.70, 0.85), "test": (0.85, 1.0)}


@dataclass
class ArtifactPools:
    """Segments to draw from, all (n, 500) at 250 Hz."""

    eog: np.ndarray
    emg: np.ndarray
    eeg_clean: np.ndarray | None  # only needed to train the generic denoiser
    source: Literal["eegdenoisenet", "synthetic"]


def pools_available(raw_dir: Path) -> bool:
    return all((Path(raw_dir) / f).is_file() for f in _POOL_FILES.values())


def load_pools(raw_dir: Path, split: Literal["train", "val", "test"], seed: int = 0) -> ArtifactPools:
    """One split of EEGdenoiseNet, resampled from 256 to 250 Hz.

    Segments are divided 70/15/15 by index, once, with a fixed seed. Denoisers are trained on the train
    segments. Everything a decoder is tested on uses the test segments, so no denoiser has met the exact blink
    or jaw clench it is asked to remove.
    """
    lo, hi = _SPLIT_EDGES[split]
    parts: dict[str, np.ndarray] = {}
    for i, (name, filename) in enumerate(_POOL_FILES.items()):
        raw = np.load(Path(raw_dir) / filename, allow_pickle=False)
        order = np.random.default_rng([seed, i]).permutation(len(raw))
        take = np.sort(order[int(lo * len(raw)) : int(hi * len(raw))])
        parts[name] = signal.resample_poly(raw[take], up=125, down=128, axis=-1).astype(np.float32)
    return ArtifactPools(source="eegdenoisenet", **parts)


def synthetic_pools(n: int = 2000, seed: int = 0) -> ArtifactPools:
    """Made-up blinks and muscle noise, for tests and for machines that cannot reach GitHub."""
    rng = np.random.default_rng([seed, 77])
    t = np.arange(SEG_LEN) / FS

    eog = 0.02 * np.cumsum(rng.standard_normal((n, SEG_LEN)), axis=1)  # a faint wander, so no window is flat
    for row in eog:
        for _ in range(rng.integers(0, 4)):
            row += rng.uniform(0.5, 1.5) * np.exp(
                -0.5 * ((t - rng.uniform(0, 2)) / (rng.uniform(0.15, 0.3) / 2.355)) ** 2
            )
        row += rng.uniform(-0.5, 0.5) * (t >= rng.uniform(0, 2))  # one saccade: the eye moves and stays there

    sos = signal.butter(4, (20, 120), btype="bandpass", fs=FS, output="sos")
    emg = signal.sosfiltfilt(sos, rng.standard_normal((n, SEG_LEN)), axis=-1)
    envelope = 1 + 0.8 * np.sin(2 * np.pi * rng.uniform(1, 4, (n, 1)) * t + rng.uniform(0, 2 * np.pi, (n, 1)))
    return ArtifactPools(eog.astype(np.float32), (emg * envelope).astype(np.float32), None, "synthetic")


# --------------------------------------------------------------------------------------------------
# Levels
# --------------------------------------------------------------------------------------------------
def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def snr_gain(clean: np.ndarray, artifact: np.ndarray, snr_db: float) -> float:
    """The factor that brings `artifact` to `snr_db` below (or above) `clean`."""
    level = _rms(artifact)
    if level == 0.0:
        raise ValueError("the artifact is flat, so no gain can reach the requested SNR")
    return _rms(clean) / (level * 10 ** (snr_db / 10))


def scale_to_snr(clean: np.ndarray, artifact: np.ndarray, snr_db: float) -> np.ndarray:
    """Return gain * artifact such that 10*log10(rms(clean) / rms(gain*artifact)) == snr_db."""
    return snr_gain(clean, artifact, snr_db) * artifact


def realised_snr_db(clean: np.ndarray, artifact: np.ndarray) -> float:
    """The SNR that two arrays actually have, in the same convention."""
    return 10.0 * float(np.log10(_rms(clean) / _rms(artifact)))


def eog_gains(ch_positions: np.ndarray = CH_POSITIONS) -> np.ndarray:
    """How strongly a blink reaches each electrode: exp(-distance to Fpz / 0.5), (16,)."""
    fpz = ch_positions[KEEP_NAMES.index("Fpz")]
    angle = np.arccos(np.clip(ch_positions @ fpz, -1.0, 1.0))
    return np.exp(-angle / L_EOG)


# --------------------------------------------------------------------------------------------------
# One artifact at a time. Each returns (16, L), at an arbitrary scale.
# --------------------------------------------------------------------------------------------------
def _random_windows(pool: np.ndarray, n: int, L: int, rng: np.random.Generator) -> np.ndarray:
    """n random segments, each cut at a random start: (n, L), zero mean."""
    rows = rng.integers(len(pool), size=n)
    starts = rng.integers(pool.shape[1] - L + 1, size=n)
    out = np.stack([pool[r, s : s + L] for r, s in zip(rows, starts, strict=True)]).astype(np.float64)
    return out - out.mean(axis=1, keepdims=True)


def _eog(L: int, pools: ArtifactPools, rng: np.random.Generator, pos: np.ndarray, meta: dict) -> np.ndarray:
    """One blink or saccade, seen by every electrode at once, strongest at the forehead."""
    return np.outer(eog_gains(pos), _random_windows(pools.eog, 1, L, rng)[0])


def _emg(L: int, pools: ArtifactPools, rng: np.random.Generator, pos: np.ndarray, meta: dict) -> np.ndarray:
    """Independent muscle noise on every electrode, with a random weight per electrode.

    Segments in the pool differ in amplitude by a factor of a few hundred. Each one is brought to unit RMS
    first; otherwise the loudest segment would decide everything and the weights nothing.
    """
    seg = _random_windows(pools.emg, len(pos), L, rng)
    seg /= np.sqrt(np.mean(seg**2, axis=1, keepdims=True))
    return seg * (0.3 + 0.7 * rng.uniform(size=(len(pos), 1)))


def _pop(L: int, pools: ArtifactPools, rng: np.random.Generator, pos: np.ndarray, meta: dict) -> np.ndarray:
    """One dry electrode loses contact: a jump that decays over 50 to 300 ms, on one decoding channel."""
    t = np.arange(L) / FS
    channel = int(rng.integers(N_OCC))
    onset = rng.uniform(0, L / FS - 0.3)
    tau = rng.uniform(0.05, 0.3)
    out = np.zeros((len(pos), L))
    late = t >= onset
    out[channel, late] = np.exp(-(t[late] - onset) / tau)
    meta["pop"] = {"channel": channel, "onset_s": onset, "tau_s": tau}
    return out


def _drift(L: int, pools: ArtifactPools, rng: np.random.Generator, pos: np.ndarray, meta: dict) -> np.ndarray:
    """Sweat and half-cell potentials: three very slow waves and a slope, shared by all channels."""
    t = np.arange(L) / FS
    f, amp, phase = rng.uniform(0.05, 0.5, 3), rng.uniform(0.5, 1.0, 3), rng.uniform(0, 2 * np.pi, 3)
    wave = (amp[:, None] * np.sin(2 * np.pi * f[:, None] * t + phase[:, None])).sum(axis=0)
    wave += rng.uniform(-1.0, 1.0) * t
    return rng.uniform(0.5, 1.5, (len(pos), 1)) * wave


_MAKERS = {"eog": _eog, "emg": _emg, "pop": _pop, "drift": _drift}


# --------------------------------------------------------------------------------------------------
# Injection
# --------------------------------------------------------------------------------------------------
def inject(
    x: np.ndarray,
    kind: str,
    snr_db: float,
    pools: ArtifactPools,
    rng: np.random.Generator,
    ch_positions: np.ndarray = CH_POSITIONS,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Add one kind of artifact to a raw trial.

    x: (16, L) in microvolts, before any filtering. Returns the noisy trial and a record of what was added.

    "mixed" is the headline condition. Drift is always there; a blink, muscle noise and an electrode pop join
    with probability 0.5, 0.7 and 0.2. Whatever is present gets an equal share of the RMS, and the sum is then
    scaled so that the whole mixture, not each part, sits at `snr_db`.
    """
    if kind == "clean":
        return x, {"components": []}
    if kind not in KIND_ID:
        raise ValueError(f"unknown artifact {kind!r}; choose from {list(KIND_ID)}")

    meta: dict[str, Any] = {}
    if kind == "mixed":
        parts = [name for name, p in MIX_PROB.items() if rng.uniform() < p]
    else:
        parts = [kind]

    def decoding(a: np.ndarray) -> np.ndarray:
        a = a[OCC_IDX]
        return a - a.mean(axis=1, keepdims=True)

    reference = decoding(np.asarray(x, dtype=np.float64))
    gains: dict[str, float] = {}
    total = np.zeros(x.shape, dtype=np.float64)
    for name in parts:
        a = _MAKERS[name](x.shape[1], pools, rng, ch_positions, meta)
        gains[name] = snr_gain(reference, decoding(a), snr_db)
        total += gains[name] * a
    if len(parts) > 1:
        shared = snr_gain(reference, decoding(total), snr_db)
        total *= shared
        gains = {name: g * shared for name, g in gains.items()}

    meta |= {"components": parts, "gain": gains, "snr_db": realised_snr_db(reference, decoding(total))}
    return x + total, meta


def trial_rng(
    seed: int, subject: int, block: int, target: int, snr_db: float, rep: int, kind: str
) -> np.random.Generator:
    """A generator that depends on what the trial is, not on when it is processed."""
    return np.random.default_rng([seed, subject, block, target, int(snr_db * 10) + 1000, rep, KIND_ID[kind]])


def inject_trials(
    X: np.ndarray,
    y: np.ndarray,
    block: np.ndarray,
    subject: int,
    kind: str,
    snr_db: float,
    pools: ArtifactPools,
    seed: int,
    rep: int = 0,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """`inject` for every trial of one subject. X: (n, 16, L) -> (n, 16, L) and n records."""
    if kind == "clean":
        return X, [{"components": []} for _ in y]
    noisy, metas = np.empty(X.shape, dtype=np.float64), []
    for i, (target, b) in enumerate(zip(y, block, strict=True)):
        rng = trial_rng(seed, subject, int(b), int(target), snr_db, rep, kind)
        noisy[i], meta = inject(X[i], kind, snr_db, pools, rng)
        metas.append(meta)
    return noisy, metas
