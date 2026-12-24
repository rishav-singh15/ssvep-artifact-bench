"""The experiment: every subject takes a turn as the stranger.

For one test subject the loop is

    clean trials -> inject artifacts -> denoise -> filter bank -> cut the window -> decode

and everything that was learned from data (cross-subject templates, the CNN, the in-domain denoisers) comes from
other people. Two kinds of result come out, and they must not be mixed up:

  protocol "loso"         nothing from the wearer was used with labels. CCA and FBCCA are here too; they simply
                          have nothing to learn.
  protocol "within_lobo"  the decoder was calibrated on five blocks of the wearer's own labelled trials and
                          tested on the sixth. This is the reference that calibration-free decoding is up against.
"""

from __future__ import annotations

import hashlib
import json
import logging
import multiprocessing
import os
import platform
import subprocess
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from importlib import metadata
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

from .config import CLEAN_SNR, N_OCC, N_TARGETS, OCC_IDX, Condition, ExperimentConfig, group_folds
from .data.artifacts import MIX_PROB, ArtifactPools, inject_trials, realised_snr_db
from .data.benchmark import available_subjects, load_subject, trials_to_xy
from .decoders.cca import band_correlations, fuse_fbcca
from .decoders.trca import CrossSubjectETRCA, TRCAStats, leave_one_block_out_scores
from .denoisers import Denoiser, ICADenoiser, make_denoiser
from .metrics import itr_bits_per_min
from .preprocessing import FilterBank, apply_filter_bank, crop_window, long_segment

log = logging.getLogger(__name__)

PROTOCOL = {
    "cca": "loso", "fbcca": "loso", "xs_etrca": "loso", "cnn": "loso",
    "trca": "within_lobo", "etrca": "within_lobo",
}  # fmt: skip
COMPONENT_BIT = {name: 1 << i for i, name in enumerate(MIX_PROB)}  # eog=1, emg=2, pop=4, drift=8
CNN_VAL_SUBJECTS = 3


# --------------------------------------------------------------------------------------------------
# Data sources
# --------------------------------------------------------------------------------------------------
class DataSource(Protocol):
    @property
    def subjects(self) -> list[int]: ...

    def load(self, subject: int) -> np.ndarray:
        """(16, 1500, 40, n_blocks)"""


@dataclass
class CachedBenchmark:
    """The real recordings, from data/cache/benchmark."""

    cache_dir: Path

    @property
    def subjects(self) -> list[int]:
        return available_subjects(self.cache_dir)

    def load(self, subject: int) -> np.ndarray:
        return load_subject(subject, self.cache_dir)


@dataclass
class SyntheticBenchmark:
    """Generated signals, held in memory."""

    data: dict[int, np.ndarray]

    @property
    def subjects(self) -> list[int]:
        return sorted(self.data)

    def load(self, subject: int) -> np.ndarray:
        return self.data[subject]


def load_long_trials(source: DataSource, subject: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All trials of a subject as 1.4 s pieces: X (n, 16, 350) float64, y (n,), block (n,)."""
    data = source.load(subject)
    X, y, block = trials_to_xy(data, range(data.shape[-1]))
    return long_segment(X).astype(np.float64), y, block


# --------------------------------------------------------------------------------------------------
# Decoding one cleaned set of trials
# --------------------------------------------------------------------------------------------------
@dataclass
class TrainedModels:
    """What other people's data has taught, ready to be applied to one test subject."""

    xs: dict[float, CrossSubjectETRCA] = field(default_factory=dict)  # window -> model
    cnn: dict[float, Any] = field(default_factory=dict)


class Stopwatch:
    """Adds up seconds per (condition, stage), so that the runner can price a smaller grid."""

    def __init__(self) -> None:
        self.seconds: dict[tuple, float] = defaultdict(float)

    @contextmanager
    def time(self, *key):
        start = time.perf_counter()
        yield
        self.seconds[key] += time.perf_counter() - start


def decode(
    fbx: np.ndarray,
    y: np.ndarray,
    block: np.ndarray,
    windows: dict[str, tuple[float, ...]],
    models: TrainedModels,
    watch: Stopwatch | None = None,
    key: tuple = (),
) -> dict[tuple[str, float], np.ndarray]:
    """Scores for every requested (decoder, window). fbx: (n_bands, n, 9, 350) -> {(name, T): (n, 40)}."""
    watch = watch or Stopwatch()
    out: dict[tuple[str, float], np.ndarray] = {}
    for T in sorted({w for wins in windows.values() for w in wins}):
        wanted = {name for name, wins in windows.items() if T in wins}
        Xw = crop_window(fbx, T)
        if wanted & {"cca", "fbcca"}:
            with watch.time(*key, "cca"):
                rho = band_correlations(Xw if "fbcca" in wanted else Xw[:1])
                if "cca" in wanted:
                    out["cca", T] = rho[0]  # plain CCA is FBCCA's first sub-band
                if "fbcca" in wanted:
                    out["fbcca", T] = fuse_fbcca(rho)
        for name in ("trca", "etrca"):
            if name in wanted:
                with watch.time(*key, name):
                    out[name, T] = leave_one_block_out_scores(Xw, y, block, (name,))[name]
        if "xs_etrca" in wanted:
            with watch.time(*key, "xs_etrca"):
                out["xs_etrca", T] = models.xs[T].decision_scores(Xw)
        if "cnn" in wanted:
            with watch.time(*key, "cnn"):
                out["cnn", T] = models.cnn[T].decision_scores(Xw[:1])
    return out


def _margin(scores: np.ndarray) -> np.ndarray:
    """Best score minus second best."""
    top = np.partition(scores, -2, axis=1)[:, -2:]
    return top[:, 1] - top[:, 0]


# --------------------------------------------------------------------------------------------------
# One test subject
# --------------------------------------------------------------------------------------------------
@dataclass
class Context:
    """Everything a worker needs. Built once, sent to each process."""

    cfg: ExperimentConfig
    source: DataSource
    pools: ArtifactPools
    fb: FilterBank
    denoisers: list[str]
    models_dir: Path
    xs_pool: dict[float, TRCAStats] = field(default_factory=dict)
    cnn_paths: dict[int, dict[float, Path]] = field(default_factory=dict)  # test subject -> window -> weights


@dataclass
class SubjectResult:
    predictions: pd.DataFrame
    audit: pd.DataFrame
    ica: pd.DataFrame
    seconds: dict[tuple, float]


def subject_stats(source: DataSource, subject: int, fb: FilterBank, windows: list[float]) -> dict[float, TRCAStats]:
    """What one subject contributes to the cross-subject pool: clean trials, summed per class and window."""
    X, y, _ = load_long_trials(source, subject)
    fbx = apply_filter_bank(X[:, OCC_IDX], fb)
    return {T: TRCAStats.from_trials(crop_window(fbx, T), y, [subject]) for T in windows}


def models_for(ctx: Context, subject: int) -> TrainedModels:
    """Cross-subject models for one test subject, built without a single trial of theirs."""
    models = TrainedModels()
    if ctx.xs_pool:
        own = subject_stats(ctx.source, subject, ctx.fb, list(ctx.xs_pool))
        for T, pool in ctx.xs_pool.items():
            models.xs[T] = CrossSubjectETRCA().fit_pool(pool.without(own[T]), test_subject=subject)
    for T, path in ctx.cnn_paths.get(subject, {}).items():
        from .decoders.cnn import CNNDecoder

        trained_on = json.loads(Path(path).with_suffix(".json").read_text(encoding="utf-8"))["train_subjects"]
        if subject in trained_on:
            raise RuntimeError(f"leakage: {path} was trained on test subject {subject}")
        models.cnn[T] = CNNDecoder(T=T, threads=1).load(path)
    return models


def evaluate_subject(ctx: Context, subject: int) -> SubjectResult:
    """Run the whole grid for one held-out subject."""
    cfg, watch = ctx.cfg, Stopwatch()
    X, y, block = load_long_trials(ctx.source, subject)
    models = models_for(ctx, subject)
    fixed: dict[str, Denoiser] = {
        name: make_denoiser(name, test_subject=subject, models_dir=ctx.models_dir)
        for name in ctx.denoisers
        if not name.startswith("ica")
    }
    clean_band = crop_window(apply_filter_bank(X[:, OCC_IDX], ctx.fb), 1.0)[0]
    centred = X[:, OCC_IDX] - X[:, OCC_IDX].mean(axis=-1, keepdims=True)

    frames, audit, ica_rows = [], [], []
    for cond in cfg.conditions():
        for rep in range(1 if cond.artifact == "clean" else cfg.n_reps):
            key = (cond.artifact, cond.snr_db)
            with watch.time(*key, "inject"):
                noisy, metas = inject_trials(X, y, block, subject, cond.artifact, cond.snr_db, ctx.pools, cfg.seed, rep)
            present = np.array([sum(COMPONENT_BIT[c] for c in m["components"]) for m in metas], dtype=np.int8)
            added = (noisy - X)[:, OCC_IDX]
            added = added - added.mean(axis=-1, keepdims=True)
            added_db = realised_snr_db(centred, added) if np.any(added) else CLEAN_SNR
            ica: ICADenoiser | None = None
            for name in ctx.denoisers:
                with watch.time(*key, f"denoise:{name}"):
                    if name.startswith("ica"):
                        # Both ICA versions share one decomposition and differ only in what they throw away.
                        ica = ica or make_denoiser("ica", seed=cfg.seed % 10_000 + subject).fit(noisy)
                        denoiser = ica.with_pop_rule(name == "ica")
                        ica_rows.append(
                            {"subject": subject, "denoiser": name, "artifact": cond.artifact,
                             "snr_db": cond.snr_db, "rep": rep, **denoiser.info}
                        )  # fmt: skip
                    else:
                        denoiser = fixed[name].fit(noisy)
                    cleaned = np.asarray(denoiser.transform(noisy))
                    if cleaned.shape != (len(noisy), N_OCC, noisy.shape[-1]):
                        raise ValueError(
                            f"{name} returned {cleaned.shape}; expected (trials, {N_OCC} decoding channels, samples)"
                        )
                with watch.time(*key, "filter"):
                    fbx = apply_filter_bank(cleaned, ctx.fb)
                # What is still wrong with the signal, as the decoder meets it. The filters are linear, so without a
                # denoiser this is exactly the artifact, and with one it is what was left behind or damaged.
                wrong = crop_window(fbx, 1.0)[0] - clean_band
                if np.any(wrong):
                    audit.append(
                        {"subject": subject, "artifact": cond.artifact, "snr_db": cond.snr_db, "rep": rep,
                         "denoiser": name, "snr_added_db": added_db, "snr_in_band_db": realised_snr_db(clean_band, wrong),
                         **{f"share_{c}": float(np.mean((present & bit) > 0)) for c, bit in COMPONENT_BIT.items()}}
                    )  # fmt: skip
                for (decoder, T), scores in decode(fbx, y, block, cond.windows, models, watch, key).items():
                    pred = scores.argmax(axis=1)
                    frames.append(
                        pd.DataFrame(
                            {
                                "subject": np.int16(subject),
                                "block": block.astype(np.int8),
                                "target": y.astype(np.int8),
                                "decoder": decoder,
                                "denoiser": name,
                                "artifact": cond.artifact,
                                "snr_db": np.float32(cond.snr_db),
                                "window_s": np.float32(T),
                                "rep": np.int8(rep),
                                "pred": pred.astype(np.int8),
                                "correct": pred == y,
                                "score_margin": _margin(scores).astype(np.float32),
                                "protocol": PROTOCOL[decoder],
                                "components": present,
                            }
                        )
                    )
    predictions = pd.concat(frames, ignore_index=True)
    for col in ("decoder", "denoiser", "artifact", "protocol"):
        predictions[col] = predictions[col].astype("category")
    return SubjectResult(predictions, pd.DataFrame(audit), pd.DataFrame(ica_rows), dict(watch.seconds))


# --------------------------------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------------------------------
KEYS = ["subject", "decoder", "denoiser", "artifact", "snr_db", "window_s", "protocol"]


def summarise(pred: pd.DataFrame) -> pd.DataFrame:
    """One row per subject and condition, with accuracy and ITR.

    ITR is worked out from each subject's own accuracy. Averaging accuracies first and converting afterwards
    gives a different (smaller) number, because the ITR curve bends upwards.
    """
    out = pred.groupby(KEYS, observed=True, sort=True)["correct"].agg(accuracy="mean", n_trials="size").reset_index()
    out["snr_db"] = out["snr_db"].astype(float)
    out["window_s"] = out["window_s"].astype(float).round(3)
    for col in ("decoder", "denoiser", "artifact", "protocol"):
        out[col] = out[col].astype(str)
    out["itr_bpm"] = [itr_bits_per_min(p, N_TARGETS, T) for p, T in zip(out["accuracy"], out["window_s"], strict=True)]
    return out[[*KEYS, "accuracy", "itr_bpm", "n_trials"]]


# --------------------------------------------------------------------------------------------------
# Preparation that all subjects share
# --------------------------------------------------------------------------------------------------
def build_xs_pool(
    source: DataSource, subjects: list[int], fb: FilterBank, windows: list[float]
) -> dict[float, TRCAStats]:
    """Sum everyone's clean statistics. Each test subject is subtracted again before a model is made."""
    pool: dict[float, TRCAStats] = {}
    for s in subjects:
        for T, stats in subject_stats(source, s, fb, windows).items():
            pool[T] = pool[T] + stats if T in pool else stats
    return pool


def prepare_cnns(
    source: DataSource,
    subjects: list[int],
    fb: FilterBank,
    windows: list[float],
    out_dir: Path,
    seed: int,
    threads: int = 2,
) -> dict[int, dict[float, Path]]:
    """Train one CNN per fold of subjects and window on clean data: leave-seven-out with 35 subjects.

    Three of the training subjects are set aside to decide when to stop. Weights are cached with a list of the
    subjects that went in.
    """
    from .decoders.cnn import CNNDecoder

    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[int, dict[float, Path]] = {s: {} for s in subjects}
    band1 = replace_bands(fb, 1)
    long = {}
    for s in subjects:
        X, y, _ = load_long_trials(source, s)
        long[s] = (apply_filter_bank(X[:, OCC_IDX], band1)[0].astype(np.float32), y)
    for i, held_out in enumerate(group_folds(subjects)):
        rest = [s for s in subjects if s not in held_out]
        rng = np.random.default_rng([seed, i, 11])
        val = sorted(rng.choice(rest, size=min(CNN_VAL_SUBJECTS, len(rest) - 1), replace=False).tolist())
        train = [s for s in rest if s not in val]
        for T in windows:
            path = out_dir / f"fold{i}_T{T:g}.pt"
            sidecar = {"train_subjects": train, "val_subjects": val, "test_subjects": held_out, "window_s": T}
            meta = path.with_suffix(".json")
            old = json.loads(meta.read_text(encoding="utf-8")) if meta.is_file() and path.is_file() else {}
            if {k: old.get(k) for k in sidecar} != sidecar:

                def gather(ids: list[int], T: float = T) -> tuple[np.ndarray, np.ndarray]:
                    return (
                        np.concatenate([crop_window(long[s][0], T) for s in ids]),
                        np.concatenate([long[s][1] for s in ids]),
                    )

                start = time.time()
                model = CNNDecoder(T=T, seed=seed + i, threads=threads).fit(*gather(train), *gather(val))
                model.save(path)
                sidecar["history"] = model.history
                sidecar["train_seconds"] = round(time.time() - start, 1)
                meta.write_text(json.dumps(sidecar, indent=1), encoding="utf-8")
                log.info(
                    "CNN fold %d, %.1f s window: %d epochs, best validation accuracy %.3f (%.0f s)",
                    i, T, len(model.history), max(h["val_accuracy"] for h in model.history), time.time() - start,
                )  # fmt: skip
            for s in held_out:
                paths[s][T] = path
    return paths


def replace_bands(fb: FilterBank, n: int) -> FilterBank:
    """The first n sub-bands of a filter bank."""
    return FilterBank(fb.sos[:n], fb.weights[:n])


# --------------------------------------------------------------------------------------------------
# The runner
# --------------------------------------------------------------------------------------------------
def estimate_seconds(cfg: ExperimentConfig, seconds: dict[tuple, float]) -> float:
    """Price one subject under `cfg`, from the stage timings of a subject that ran a larger grid."""
    keep = {(c.artifact, c.snr_db): set(c.windows) for c in cfg.conditions()}
    total = 0.0
    for (artifact, snr, stage), sec in seconds.items():
        if (artifact, snr) not in keep:
            continue
        needs = {"cca": {"cca", "fbcca"}}.get(stage, {stage})
        if stage in ("inject", "filter") or stage.startswith("denoise") or needs & keep[artifact, snr]:
            total += sec
    return total


def reduce_to_budget(
    cfg: ExperimentConfig, subjects: list[int], seconds: dict[tuple, float]
) -> tuple[ExperimentConfig, list[int], list[str]]:
    """Trim the grid in a fixed order until the estimate fits: -10 dB, then TRCA, then subjects beyond 20."""
    notes: list[str] = []
    if cfg.time_budget_min is None:
        return cfg, subjects, notes

    def minutes() -> float:
        return estimate_seconds(cfg, seconds) * (len(subjects) - 1) / max(1, cfg.n_jobs) / 60

    log.info("estimated time for the remaining subjects: %.0f min (budget %.0f)", minutes(), cfg.time_budget_min)
    if minutes() > cfg.time_budget_min and -10 in cfg.snr_db:
        cfg = replace(cfg, snr_db=[s for s in cfg.snr_db if s != -10])
        notes.append("dropped snr_db=-10")
    if minutes() > cfg.time_budget_min and "trca" in cfg.decoders:
        cfg = replace(cfg, decoders=[d for d in cfg.decoders if d != "trca"])
        notes.append("dropped the trca decoder (etrca stays)")
    if minutes() > cfg.time_budget_min and len(subjects) > 20:
        subjects = subjects[:20]
        notes.append("kept only the first 20 subjects")
    for note in notes:
        log.warning("over budget: %s", note)
    return cfg, subjects, notes


def source_fingerprint() -> str:
    """Hash of every module that can change a number, so a result can be tied to the code that made it."""
    h = hashlib.sha256()
    root = Path(__file__).resolve().parent
    for path in sorted(root.rglob("*.py")):
        if path.name not in ("plotting.py", "labels.py"):  # these only decide what things look like
            h.update(path.relative_to(root).as_posix().encode())
            h.update(path.read_bytes())
    return h.hexdigest()[:16]


def git_commit() -> str | None:
    """Short commit id if this is a git checkout, else None."""
    try:
        done = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parent, capture_output=True, text=True, timeout=10,
        )  # fmt: skip
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.strip() or None if done.returncode == 0 else None


def versions() -> dict[str, str]:
    found = {"python": platform.python_version()}
    for name in ("numpy", "scipy", "scikit-learn", "pandas", "torch"):
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return found


def update_manifest(path: Path, name: str, entry: dict[str, Any]) -> None:
    """run_manifest.json keeps one entry per run name."""
    manifest = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    manifest[name] = entry
    path.write_text(json.dumps(manifest, indent=1, default=str), encoding="utf-8")


_CTX: Context | None = None


def _init_worker(ctx: Context) -> None:
    global _CTX
    _CTX = ctx
    try:
        import torch

        torch.set_num_threads(1)
    except ImportError:
        pass


def _work(subject: int) -> tuple[int, SubjectResult]:
    assert _CTX is not None
    return subject, evaluate_subject(_CTX, subject)


def resolve_denoisers(cfg: ExperimentConfig, subjects: list[int], models_dir: Path) -> tuple[list[str], list[str]]:
    """Split the wanted denoisers into those that can run and those whose network has not been trained."""
    from .denoisers.learned import find_model

    ready, missing = [], []
    for name in cfg.denoisers:
        needs_model = name.startswith("ld_")
        ok = not needs_model or all(find_model(name, s, models_dir) is not None for s in subjects)
        (ready if ok else missing).append(name)
    for name in missing:
        log.warning("%s has no trained model for every subject in %s; it is not run", name, models_dir)
    return ready, missing


def run_experiment(
    cfg: ExperimentConfig,
    data_source: DataSource,
    pools: ArtifactPools,
    fb: FilterBank,
    models_dir: Path = Path("models"),
    work_dir: Path = Path("data/cache"),
    save: bool = True,
) -> pd.DataFrame:
    """Run a grid and return one row per trial, decoder, denoiser and condition.

    With `save`, writes to cfg.output_dir: raw_predictions_{name}.parquet, summary_{name}.csv,
    signal_audit_{name}.csv, ica_rejections_{name}.csv and an entry in run_manifest.json. Each subject is
    written as soon as it is finished, and a run that was interrupted picks up where it stopped.
    """
    start = time.time()
    subjects = [s for s in cfg.subjects if s in set(data_source.subjects)]
    if cfg.max_subjects:
        subjects = subjects[: cfg.max_subjects]
    if not subjects:
        raise RuntimeError("no subjects to run on; see scripts/download_data.py")
    denoisers, not_run = resolve_denoisers(cfg, subjects, models_dir)
    out_dir = Path(cfg.output_dir)
    source_hash = source_fingerprint()
    run_id = hashlib.sha256(
        json.dumps([asdict(cfg) | {"n_jobs": 0, "output_dir": ""}, denoisers, subjects, source_hash]).encode()
    ).hexdigest()[:12]
    parts = out_dir / ".parts" / f"{cfg.name}-{run_id}"
    if save:
        parts.mkdir(parents=True, exist_ok=True)

    conditions: list[Condition] = cfg.conditions()
    windows_of = lambda dec: sorted({T for c in conditions for T in c.windows.get(dec, ())})  # noqa: E731
    ctx = Context(cfg, data_source, pools, fb, denoisers, Path(models_dir))
    if len(subjects) > 1 and windows_of("xs_etrca"):
        log.info("summing cross-subject statistics over %d subjects", len(subjects))
        ctx.xs_pool = build_xs_pool(data_source, subjects, fb, windows_of("xs_etrca"))
    if len(subjects) > CNN_VAL_SUBJECTS + 1 and windows_of("cnn"):
        ctx.cnn_paths = prepare_cnns(
            data_source, subjects, fb, windows_of("cnn"), Path(work_dir) / "cnn" / f"n{len(subjects)}", cfg.seed
        )

    done: dict[int, SubjectResult] = {}

    def finish(subject: int, result: SubjectResult) -> None:
        done[subject] = result
        if save:
            result.predictions.to_parquet(parts / f"S{subject:02d}.parquet", compression="zstd", index=False)
            result.audit.to_csv(parts / f"S{subject:02d}_audit.csv", index=False)
            result.ica.to_csv(parts / f"S{subject:02d}_ica.csv", index=False)
            flat = [[*k, v] for k, v in result.seconds.items()]
            (parts / f"S{subject:02d}_seconds.json").write_text(json.dumps(flat), encoding="utf-8")
        log.info("subject %d done, %d of %d (%.0f min)", subject, len(done), len(subjects), (time.time() - start) / 60)

    def restore(subject: int) -> bool:
        stem = parts / f"S{subject:02d}"
        files = [stem.with_name(stem.name + s) for s in (".parquet", "_audit.csv", "_ica.csv", "_seconds.json")]
        if not (save and all(f.is_file() for f in files)):
            return False

        def read(path: Path) -> pd.DataFrame:
            return pd.read_csv(path) if path.stat().st_size > 2 else pd.DataFrame()

        seconds = {tuple(k): v for *k, v in json.loads(files[3].read_text(encoding="utf-8"))}
        done[subject] = SubjectResult(pd.read_parquet(files[0]), read(files[1]), read(files[2]), seconds)
        return True

    # The first subject runs alone and is used to price the rest.
    first = subjects[0]
    if not restore(first):
        finish(first, evaluate_subject(ctx, first))
    cfg, subjects, reductions = reduce_to_budget(cfg, subjects, done[first].seconds)
    ctx.cfg = cfg

    todo = [s for s in subjects[1:] if not restore(s)]
    if cfg.n_jobs > 1 and len(todo) > 1:
        # One BLAS thread per process: two subjects side by side beat one subject on two threads.
        env = {k: "1" for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}
        before = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        try:
            with ProcessPoolExecutor(
                cfg.n_jobs, multiprocessing.get_context("spawn"), initializer=_init_worker, initargs=(ctx,)
            ) as pool:
                for subject, result in pool.map(_work, todo):
                    finish(subject, result)
        finally:
            for k, v in before.items():
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    else:
        for subject in todo:
            finish(subject, evaluate_subject(ctx, subject))

    # Subjects that ran before a reduction may hold conditions the others lack. Keep the common grid only.
    kept = pd.concat([done[s].predictions for s in subjects], ignore_index=True)
    if reductions:
        ok = pd.Series(False, index=kept.index)
        for c in cfg.conditions():
            for dec, wins in c.windows.items():
                ok |= (
                    (kept["artifact"] == c.artifact)
                    & (kept["snr_db"] == np.float32(c.snr_db))
                    & (kept["decoder"] == dec)
                    & kept["window_s"].isin([np.float32(w) for w in wins])
                )
        kept = kept[ok].reset_index(drop=True)
    for col in ("decoder", "denoiser", "artifact", "protocol"):
        kept[col] = kept[col].astype("category")

    if save:
        kept.to_parquet(out_dir / f"raw_predictions_{cfg.name}.parquet", compression="zstd", index=False)
        summarise(kept).to_csv(out_dir / f"summary_{cfg.name}.csv", index=False, float_format="%.6g")
        for kind, frames in (
            ("signal_audit", [done[s].audit for s in subjects]),
            ("ica_rejections", [done[s].ica for s in subjects]),
        ):
            frames = [f for f in frames if len(f)]
            if frames:
                pd.concat(frames).to_csv(out_dir / f"{kind}_{cfg.name}.csv", index=False, float_format="%.6g")
        update_manifest(
            out_dir / "run_manifest.json",
            cfg.name,
            {
                "config": asdict(cfg),
                "subjects": subjects,
                "n_subjects": len(subjects),
                "artifact_source": pools.source,
                "denoisers_run": denoisers,
                "denoisers_not_run": not_run,
                "reductions": reductions,
                "wall_minutes": round((time.time() - start) / 60, 1),
                "cpu_count": os.cpu_count(),
                "versions": versions(),
                "source_fingerprint": source_hash,
                "git_commit": git_commit(),
            },
        )
    return kept


__all__ = [
    "CLEAN_SNR",
    "CachedBenchmark",
    "Context",
    "DataSource",
    "SyntheticBenchmark",
    "build_xs_pool",
    "decode",
    "evaluate_subject",
    "models_for",
    "run_experiment",
    "summarise",
]
