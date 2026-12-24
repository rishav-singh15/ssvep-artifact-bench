"""Recompute a few people from scratch and compare them with the published numbers.

    python scripts/verify_results.py --subjects 4,29

Results are only as good as the code that made them, and code keeps moving. This runs the full grid for the given
people with the code as it is now, and compares every accuracy with results/summary_default.csv. It needs the
cached dataset, EEGdenoiseNet and the networks in models/. The CNN is included if its weights are still in
data/cache/cnn, and skipped otherwise.
"""

from __future__ import annotations

import os

# The benchmark's worker processes use one thread each. Rounding depends on the number of threads, and ICA can turn a
# difference in the sixteenth digit into a different trial or two, so the check has to use one thread as well.
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ssvep_bench.config import SubGrid, load_config, parse_subjects  # noqa: E402
from ssvep_bench.data.artifacts import load_pools  # noqa: E402
from ssvep_bench.evaluation import (  # noqa: E402
    KEYS,
    CachedBenchmark,
    Context,
    build_xs_pool,
    evaluate_subject,
    prepare_cnns,
    source_fingerprint,
    summarise,
    versions,
)
from ssvep_bench.preprocessing import design_filter_bank  # noqa: E402

log = logging.getLogger("verify_results")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subjects", default="4,29")
    p.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    p.add_argument("--results-dir", type=Path, default=ROOT / "results")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    cfg = load_config(args.config)
    stored = pd.read_csv(args.results_dir / f"summary_{cfg.name}.csv")
    everyone = sorted(stored["subject"].unique().tolist())
    source, fb = CachedBenchmark(ROOT / "data/cache/benchmark"), design_filter_bank()
    cnn_dir = ROOT / "data/cache/cnn" / f"n{len(everyone)}"
    if not any(cnn_dir.glob("*.pt")):
        cfg = replace(cfg, ablation=[SubGrid(**vars(g)) for g in cfg.ablation if g.decoders != ["cnn"]])
        log.info("no cached CNN weights, so the CNN is left out")
    windows = sorted({T for c in cfg.conditions() for T in c.windows.get("xs_etrca", ())})
    ctx = Context(cfg, source, load_pools(ROOT / "data/raw/eegdenoisenet", "test"), fb, cfg.denoisers, ROOT / "models")
    ctx.xs_pool = build_xs_pool(source, everyone, fb, windows)
    cnn_windows = sorted({T for c in cfg.conditions() for T in c.windows.get("cnn", ())})
    if cnn_windows:
        ctx.cnn_paths = prepare_cnns(source, everyone, fb, cnn_windows, cnn_dir, cfg.seed)

    subjects, worst, rows, changed = parse_subjects(args.subjects), 0.0, 0, 0
    for s in subjects:
        start = time.time()
        fresh = summarise(evaluate_subject(ctx, s).predictions)
        both = fresh.merge(stored, on=KEYS, suffixes=("_now", "_then"), validate="one_to_one")
        if len(both) != len(fresh):
            sys.exit(f"subject {s}: {len(fresh) - len(both)} conditions are not in the stored summary")
        diff = np.abs(both["accuracy_now"] - both["accuracy_then"])
        worst, rows, changed = max(worst, float(diff.max())), rows + len(both), changed + int((diff > 1e-5).sum())
        if (diff > 1e-5).any():
            log.info("\n%s", both[diff > 1e-5][[*KEYS, "accuracy_now", "accuracy_then"]].to_string(index=False))
        log.info(
            "subject %d: %d conditions, largest difference %.2g (%.0f s)", s, len(both), diff.max(), time.time() - start
        )
    report = {
        "subjects": subjects,
        "conditions_compared": rows,
        "conditions_that_differ": changed,
        "largest_difference_in_accuracy": round(worst, 6),
        "source_fingerprint": source_fingerprint(),
        "versions": versions(),
    }
    (args.results_dir / "verification.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    log.info("%d of %d conditions differ", changed, rows)
    sys.exit(1 if changed else 0)


if __name__ == "__main__":
    main()
