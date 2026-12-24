"""The Tsinghua SSVEP benchmark: load, crop to the 16 channels used here, cache, slice into trials."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ..config import KEEP_CH, N_SAMPLES, N_TARGETS

log = logging.getLogger(__name__)

RAW_SHAPE = (64, 1500, 40, 6)


def raw_path(subject: int, raw_dir: Path) -> Path | None:
    """The .mat file of a subject, under either of the two names it has been published with."""
    for name in (f"S{subject}.mat", f"S{subject:02d}.mat"):
        if (Path(raw_dir) / name).is_file():
            return Path(raw_dir) / name
    return None


def load_subject_mat(path: Path) -> np.ndarray:
    """Read one subject and keep the 16 channels of `KEEP_CH`: float32, (16, 1500, 40, 6).

    Files saved as MATLAB v7.3 are HDF5 underneath and come out of h5py with their axes reversed.
    """
    from scipy.io import loadmat

    try:
        data = loadmat(path, variable_names=["data"])["data"]
    except NotImplementedError:
        import h5py

        with h5py.File(path, "r") as f:
            data = np.asarray(f["data"]).transpose(3, 2, 1, 0)
    if data.shape[:3] != RAW_SHAPE[:3]:
        raise ValueError(f"{path}: expected (64, 1500, 40, blocks), got {data.shape}")
    return np.ascontiguousarray(data[list(KEEP_CH)], dtype=np.float32)


def cache_subject(subject: int, raw_dir: Path, cache_dir: Path, delete_raw: bool = False) -> Path:
    """Write cache_dir/S{subject:02d}.npz with key 'data', and optionally drop the 106 MB original."""
    src = raw_path(subject, raw_dir)
    if src is None:
        raise FileNotFoundError(f"no .mat file for subject {subject} in {raw_dir}")
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / f"S{subject:02d}.npz"
    np.savez(dest, data=load_subject_mat(src))
    if delete_raw:
        src.unlink()
    log.info("cached subject %d -> %s", subject, dest)
    return dest


def load_subject(subject: int, cache_dir: Path) -> np.ndarray:
    """(16, 1500, 40, 6) float32 from the cache."""
    with np.load(Path(cache_dir) / f"S{subject:02d}.npz") as z:
        return z["data"]


def available_subjects(cache_dir: Path) -> list[int]:
    """Subject ids that have been cached, in order."""
    return sorted(int(p.stem[1:]) for p in Path(cache_dir).glob("S[0-9][0-9].npz"))


def trials_to_xy(data: np.ndarray, blocks: Sequence[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unroll (16, 1500, 40, n_blocks) into trials.

    Returns X (n, 16, 1500), y (n,) target index and block (n,), ordered by block and then target.
    """
    if data.shape[1:3] != (N_SAMPLES, N_TARGETS):
        raise ValueError(f"expected (channels, {N_SAMPLES}, {N_TARGETS}, blocks), got {data.shape}")
    blocks = list(blocks)
    X = data[..., blocks].transpose(3, 2, 0, 1).reshape(-1, data.shape[0], N_SAMPLES)
    y = np.tile(np.arange(N_TARGETS), len(blocks))
    return X, y, np.repeat(np.asarray(blocks), N_TARGETS)


def read_loc_labels(path: Path) -> list[str]:
    """Electrode names from an EEGLAB .loc file, in row order."""
    rows = [line.split() for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines()]
    return [r[3] for r in rows if len(r) >= 4]
