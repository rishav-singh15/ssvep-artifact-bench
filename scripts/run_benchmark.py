"""Run an experiment grid.

    python scripts/run_benchmark.py --config configs/default.yaml

Reads data/cache/benchmark (or makes synthetic signals, if the config says so) and writes to results/.
With `--with-stats` the statistical tests and the headline are computed as well.
"""

from __future__ import annotations

import os

# One thread per process, set before NumPy is loaded. It is as fast, because subjects run side by side, and it makes a
# rerun repeat the published numbers exactly: rounding depends on the number of threads.
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import argparse  # noqa: E402
import logging  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ssvep_bench.config import load_config  # noqa: E402
from ssvep_bench.data.artifacts import load_pools, pools_available, synthetic_pools  # noqa: E402
from ssvep_bench.data.synthetic import make_synthetic_benchmark  # noqa: E402
from ssvep_bench.evaluation import CachedBenchmark, SyntheticBenchmark, run_experiment, summarise  # noqa: E402
from ssvep_bench.preprocessing import design_filter_bank  # noqa: E402

MIN_REAL_SUBJECTS = 5


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=None, help="overrides output_dir in the config")
    p.add_argument("--n-jobs", type=int, default=None)
    p.add_argument("--cache-dir", type=Path, default=ROOT / "data/cache/benchmark")
    p.add_argument("--edn-dir", type=Path, default=ROOT / "data/raw/eegdenoisenet")
    p.add_argument("--models-dir", type=Path, default=ROOT / "models")
    p.add_argument(
        "--denoiser", action="append", default=[], metavar="MODULE:CLASS",
        help="add a denoiser of your own to the grid, for example my_denoiser:MyDenoiser",
    )  # fmt: skip
    p.add_argument("--with-stats", action="store_true", help="also run run_stats.py and write headline.json")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    cfg = load_config(args.config)
    out = args.output_dir or ROOT / cfg.output_dir
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(Path.cwd()))  # so that --denoiser finds a file in the folder you are in
    cfg = replace(cfg, output_dir=str(out), n_jobs=args.n_jobs or cfg.n_jobs, denoisers=cfg.denoisers + args.denoiser)

    if cfg.data_mode == "synthetic":
        source = SyntheticBenchmark(make_synthetic_benchmark(max(cfg.subjects), seed=cfg.seed % 1000))
        pools = synthetic_pools()
    else:
        source = CachedBenchmark(args.cache_dir)
        if len(source.subjects) < MIN_REAL_SUBJECTS:
            sys.exit(
                f"found {len(source.subjects)} cached subjects in {args.cache_dir}; at least "
                f"{MIN_REAL_SUBJECTS} are needed. Run: python scripts/download_data.py --dataset all"
            )
        if pools_available(args.edn_dir):
            pools = load_pools(args.edn_dir, "test")
        else:
            logging.warning("EEGdenoiseNet not found; using synthetic blinks and muscle noise")
            pools = synthetic_pools()

    start = time.time()
    pred = run_experiment(cfg, source, pools, design_filter_bank(), args.models_dir, ROOT / "data/cache")
    logging.info("%d predictions in %.1f min -> %s", len(pred), (time.time() - start) / 60, out)
    table = summarise(pred).pivot_table(
        index=["artifact", "snr_db", "denoiser"], columns=["decoder", "window_s"], values="accuracy"
    )
    print(table.round(3).to_string())

    if args.with_stats:
        common = ["--name", cfg.name, "--results-dir", str(out)]
        subprocess.run([sys.executable, str(ROOT / "scripts/run_stats.py"), *common], check=True)
        subprocess.run([sys.executable, str(ROOT / "scripts/make_figures.py"), "--headline", *common], check=True)


if __name__ == "__main__":
    main()
