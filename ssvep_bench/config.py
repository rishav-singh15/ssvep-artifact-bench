"""What the recording looks like, and what the experiment sweeps over.

Two halves. The first is facts about the dataset (channels, timing, frequencies): if a number describes the
recording it lives here and nowhere else. The second is the experiment grid and its YAML loader.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml

# --------------------------------------------------------------------------------------------------
# The recording
# --------------------------------------------------------------------------------------------------
FS: int = 250
N_TARGETS: int = 40
N_BLOCKS: int = 6
N_SAMPLES: int = 1500  # 6 s: 0.5 s before the flicker, 5 s of flicker, 0.5 s after
ONSET_SAMPLE: int = 125
LATENCY_S: float = 0.14  # the time the visual system needs before the response locks to the flicker
WINDOW_START: int = ONSET_SAMPLE + round(LATENCY_S * FS)  # 160

# Filters ring at the edges, so every trial is filtered as a longer piece and cropped afterwards.
PAD: int = 50  # 0.2 s on each side
LONG_START: int = WINDOW_START - PAD  # 110
LONG_LEN: int = FS + 2 * PAD  # 350 samples, 1.4 s

# 0-based rows of the 64-channel array. scripts/check_dataset.py and tests/test_benchmark_loader.py compare
# them with the dataset's own 64-channels.loc.
OCC_CH: tuple[int, ...] = (47, 53, 54, 55, 56, 57, 60, 61, 62)
FRONTAL_CH: tuple[int, ...] = (0, 1, 2, 3, 4)
TEMPORAL_CH: tuple[int, ...] = (23, 31)
KEEP_CH: tuple[int, ...] = OCC_CH + FRONTAL_CH + TEMPORAL_CH
KEEP_NAMES: tuple[str, ...] = (
    "Pz", "PO5", "PO3", "POz", "PO4", "PO6", "O1", "Oz", "O2",
    "Fp1", "Fpz", "Fp2", "AF3", "AF4",
    "T7", "T8",
)  # fmt: skip

# Positions inside the cropped 16-channel array.
OCC_IDX = slice(0, 9)
FRONT_IDX = slice(9, 14)
TEMP_IDX = slice(14, 16)
N_OCC: int = 9
OZ: int = KEEP_NAMES.index("Oz")

# Unit vectors for the 16 kept electrodes: MNE's 10-05 template positions divided by their length. Stored here
# so that results do not depend on whether MNE is installed; a test compares them with MNE when it is.
CH_POSITIONS: np.ndarray = np.array(
    [
        [0.0028, -0.7006, 0.7136],
        [-0.4300, -0.8822, 0.1918],
        [-0.3216, -0.8885, 0.3274],
        [0.0019, -0.8961, 0.4438],
        [0.3245, -0.8897, 0.3211],
        [0.4396, -0.8775, 0.1917],
        [-0.2523, -0.9647, 0.0758],
        [0.0009, -0.9920, 0.1265],
        [0.2564, -0.9636, 0.0756],
        [-0.3300, 0.9407, -0.0784],
        [0.0013, 0.9998, -0.0194],
        [0.3309, 0.9404, -0.0784],
        [-0.3894, 0.8878, 0.2453],
        [0.4044, 0.8801, 0.2486],
        [-0.9766, -0.1859, -0.1084],
        [0.9789, -0.1728, -0.1092],
    ]
)
CH_POSITIONS = CH_POSITIONS / np.linalg.norm(CH_POSITIONS, axis=1, keepdims=True)

# Targets are stored row by row on the 5 x 8 speller: 8, 9, ... 15 Hz, then 8.2, 9.2, ... and so on.
_k = np.arange(N_TARGETS)
FREQS: np.ndarray = np.round(8.0 + (_k % 8) + 0.2 * (_k // 8), 1)
# Joint frequency-phase modulation: each 0.2 Hz step adds half a pi. The step counts frequencies, not rows of
# the array, so targets that differ by only 0.2 Hz never share a phase.
FREQ_RANK: np.ndarray = np.round((FREQS - 8.0) / 0.2).astype(int)
PHASES: np.ndarray = (0.5 * np.pi * FREQ_RANK) % (2 * np.pi)

WINDOWS_S: tuple[float, ...] = (0.2, 0.4, 0.6, 0.8, 1.0)
GAZE_S: float = 0.5  # time to look at the next target; part of every ITR in this repo
CHANCE: float = 1.0 / N_TARGETS

SUBJECTS_DEFAULT: list[int] = list(range(1, 36))
N_FOLDS: int = 5


def group_folds(subjects: list[int], n_folds: int = N_FOLDS) -> list[list[int]]:
    """Split subjects into `n_folds` groups by dealing them out like cards.

    Subjects 1-8 had used an SSVEP speller before and 9-35 had not. Dealing in order spreads the experienced
    ones over the folds instead of piling them into the first.
    """
    ordered = sorted(subjects)
    return [ordered[i::n_folds] for i in range(min(n_folds, len(ordered)))]


# --------------------------------------------------------------------------------------------------
# The experiment
# --------------------------------------------------------------------------------------------------
ArtifactKind = Literal["clean", "eog", "emg", "pop", "drift", "mixed"]
ARTIFACT_KINDS: tuple[str, ...] = ("clean", "eog", "emg", "pop", "drift", "mixed")
DENOISERS: tuple[str, ...] = ("none", "regression", "ica", "ica_nopop", "ld_edn", "ld_indomain")
DECODERS: tuple[str, ...] = ("cca", "fbcca", "trca", "etrca", "xs_etrca", "cnn")
CLEAN_SNR: float = float("inf")  # "clean" is the limit of no artifact at all


@dataclass(frozen=True)
class Condition:
    """One artifact setting and, for each decoder evaluated under it, the decision windows."""

    artifact: str
    snr_db: float
    windows: dict[str, tuple[float, ...]]  # decoder name -> windows in seconds


@dataclass
class SubGrid:
    """A smaller grid that runs next to the main one, to keep the cost of an ablation down."""

    artifact_types: list[str]
    snr_db: list[float]
    decoders: list[str]
    windows_s: list[float] | None = None  # None: the main grid's windows


@dataclass
class ExperimentConfig:
    name: str
    data_mode: Literal["real", "synthetic"]
    subjects: list[int]
    windows_s: list[float]
    artifact_types: list[str]
    snr_db: list[float]  # not used for "clean"
    denoisers: list[str]  # names from DENOISERS, or "module:Class" for one of your own
    decoders: list[str]
    n_reps: int = 1  # independent artifact draws per trial
    seed: int = 20261223
    n_jobs: int = 2
    output_dir: str = "results"
    max_subjects: int | None = None  # keep only the first N that are available
    time_budget_min: float | None = 100.0  # above this estimate the runner trims the grid and says so
    ablation: list[SubGrid] = field(default_factory=list)  # small side grids, e.g. one artifact at a time

    def __post_init__(self) -> None:
        self.ablation = [g if isinstance(g, SubGrid) else SubGrid(**g) for g in self.ablation]
        checks = [
            ("artifact", ARTIFACT_KINDS, self.artifact_types + [a for g in self.ablation for a in g.artifact_types]),
            ("denoiser", DENOISERS, self.denoisers),
            ("decoder", DECODERS, self.decoders + [d for g in self.ablation for d in g.decoders]),
        ]
        for label, known, given in checks:
            # "module:Class" names a denoiser that lives outside this package.
            unknown = sorted(n for n in set(given) - set(known) if not (label == "denoiser" and ":" in n))
            if unknown:
                raise ValueError(f"unknown {label} {unknown}; choose from {list(known)}")
        if self.data_mode not in ("real", "synthetic"):
            raise ValueError(f"data_mode must be 'real' or 'synthetic', got {self.data_mode!r}")

    def conditions(self) -> list[Condition]:
        """The grid as a flat list, one entry per (artifact, SNR), with overlapping grids merged."""
        main = SubGrid(self.artifact_types, self.snr_db, self.decoders, self.windows_s)
        table: dict[tuple[str, float], dict[str, set[float]]] = {}
        for grid in [main, *self.ablation]:
            for kind in grid.artifact_types:
                for snr in [CLEAN_SNR] if kind == "clean" else grid.snr_db:
                    cell = table.setdefault((kind, float(snr)), {})
                    for decoder in grid.decoders:
                        cell.setdefault(decoder, set()).update(grid.windows_s or self.windows_s)
        return [
            Condition(kind, snr, {dec: tuple(sorted(wins)) for dec, wins in cell.items()})
            for (kind, snr), cell in table.items()
        ]


def parse_subjects(value: Any) -> list[int]:
    """Accept a list, 'all', or ranges such as '1-10,12'."""
    if isinstance(value, list):
        return [int(v) for v in value]
    text = str(value).strip().lower()
    if text == "all":
        return list(SUBJECTS_DEFAULT)
    out: list[int] = []
    for part in text.split(","):
        lo, _, hi = part.strip().partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def load_config(path: str | Path) -> ExperimentConfig:
    """Read an experiment grid from YAML."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    raw["subjects"] = parse_subjects(raw["subjects"])
    for key in ("snr_db", "windows_s"):
        raw[key] = [float(v) for v in raw[key]]
    return ExperimentConfig(**raw)


def save_config(cfg: ExperimentConfig, path: str | Path) -> None:
    """Write a config that `load_config` reads back unchanged."""
    Path(path).write_text(yaml.safe_dump(asdict(cfg), sort_keys=False), encoding="utf-8")
