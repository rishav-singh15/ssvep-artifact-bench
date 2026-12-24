"""Train the learned denoisers: one generic network, and one per fold of held-out subjects.

    python scripts/train_denoiser.py --variant all

Writes models/ld_edn.pt and models/ld_indomain_fold{0..4}.pt, each with a JSON file next to it that lists the
subjects whose data went in. The benchmark runner reads that list and refuses to clean a subject who is on it.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ssvep_bench.config import group_folds  # noqa: E402
from ssvep_bench.data.artifacts import load_pools, pools_available, synthetic_pools  # noqa: E402
from ssvep_bench.data.benchmark import available_subjects, load_subject, trials_to_xy  # noqa: E402
from ssvep_bench.denoisers.learned import (  # noqa: E402
    edn_sampler,
    indomain_sampler,
    save_model,
    torch_available,
    train_mlp,
    train_unet,
)
from ssvep_bench.preprocessing import long_segment  # noqa: E402

log = logging.getLogger("train_denoiser")
SEED = 20261223
SNR_EDN, SNR_INDOMAIN = (-7.0, 2.0), (-10.0, 5.0)


def _train(name: str, train_sampler, val_sampler, record: dict, args: argparse.Namespace, seed: int) -> None:
    dest = args.models_dir / name
    if torch_available():
        net, info = train_unet(
            train_sampler, val_sampler, args.segments, args.epochs, seed=seed, threads=args.threads, use_bf16=args.bf16
        )
        save_model(dest.with_suffix(".pt"), net, record | {"backend": "unet", "bf16": args.bf16} | info)
    else:
        log.warning("torch is not installed; training the MLP fallback instead")
        weights = train_mlp(train_sampler, args.segments, seed=seed, max_iter=args.epochs)
        save_model(dest.with_suffix(".npz"), weights, record | {"backend": "mlp", "n_segments": args.segments})
    log.info("saved %s", dest)


def train_edn(args: argparse.Namespace) -> None:
    train, val = (load_pools(args.edn_dir, split) for split in ("train", "val"))
    record = {
        "variant": "ld_edn",
        "trained_on": "EEGdenoiseNet only",
        "train_subjects": [],
        "test_subjects": "all",
        "snr_range_db": SNR_EDN,
    }
    _train("ld_edn", edn_sampler(train, SNR_EDN), edn_sampler(val, SNR_EDN), record, args, SEED)


def train_indomain(args: argparse.Namespace) -> None:
    subjects = available_subjects(args.cache_dir)
    folds = group_folds(subjects)
    real_artifacts = pools_available(args.edn_dir)
    pools = {
        s: load_pools(args.edn_dir, s) if real_artifacts else synthetic_pools(seed=i)
        for i, s in enumerate(("train", "val"))
    }
    for i, held_out in enumerate(folds):
        if args.fold is not None and i != args.fold:
            continue
        train_subjects = [s for s in subjects if s not in held_out]
        trials = np.concatenate(
            [
                long_segment(trials_to_xy(d, range(d.shape[-1]))[0]).astype(np.float32)
                for d in (load_subject(s, args.cache_dir) for s in train_subjects)
            ]
        )
        # One trial in ten is kept back to watch the loss on. It comes from training subjects too.
        is_val = np.random.default_rng([SEED, i]).uniform(size=len(trials)) < 0.1
        log.info("fold %d: held out %s, %d training trials", i, held_out, int((~is_val).sum()))
        record = {
            "variant": "ld_indomain",
            "fold": i,
            "trained_on": "benchmark trials of the training subjects + injected mixtures",
            "train_subjects": train_subjects,
            "test_subjects": held_out,
            "snr_range_db": SNR_INDOMAIN,
            "artifact_source": pools["train"].source,
        }
        _train(
            f"ld_indomain_fold{i}",
            indomain_sampler(trials[~is_val], pools["train"], SNR_INDOMAIN),
            indomain_sampler(trials[is_val], pools["val"], SNR_INDOMAIN),
            record,
            args,
            SEED + i,
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", choices=["edn", "indomain", "all"], default="all")
    p.add_argument("--fold", type=int, default=None, help="only this fold of the in-domain variant")
    p.add_argument("--segments", type=int, default=30_000)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--bf16", action="store_true", help="faster on CPUs with AMX; recorded in the sidecar")
    p.add_argument("--cache-dir", type=Path, default=ROOT / "data/cache/benchmark")
    p.add_argument("--edn-dir", type=Path, default=ROOT / "data/raw/eegdenoisenet")
    p.add_argument("--models-dir", type=Path, default=ROOT / "models")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s", datefmt="%H:%M:%S")

    if args.variant in ("edn", "all"):
        if pools_available(args.edn_dir):
            train_edn(args)
        else:
            log.warning("EEGdenoiseNet is not in %s, so ld_edn is not trained", args.edn_dir)
    if args.variant in ("indomain", "all"):
        if len(available_subjects(args.cache_dir)) < 5:
            log.warning("fewer than 5 cached subjects in %s, so ld_indomain is not trained", args.cache_dir)
        else:
            train_indomain(args)


if __name__ == "__main__":
    main()
