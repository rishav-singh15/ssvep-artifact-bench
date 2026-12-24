"""Fetch the data and cut it down to what the experiments need.

    python scripts/download_data.py --dataset all                   # 35 subjects, one at a time
    python scripts/download_data.py --dataset benchmark --subjects 1-10

Each subject is a 106 MB file. It is cropped to 16 channels, cached as a 23 MB .npz in data/cache/benchmark, and
the original is then removed (--keep-raw keeps it), so the disk never holds more than one of them.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ssvep_bench.config import parse_subjects  # noqa: E402
from ssvep_bench.data.benchmark import available_subjects, cache_subject  # noqa: E402
from ssvep_bench.data.download import (  # noqa: E402
    download_benchmark,
    download_eegdenoisenet,
    print_upload_instructions,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=["benchmark", "eegdenoisenet", "all"], default="all")
    p.add_argument("--subjects", default="all", help="'all', or a list such as 1-10,12")
    p.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw")
    p.add_argument("--cache-dir", type=Path, default=ROOT / "data/cache/benchmark")
    p.add_argument("--keep-raw", dest="delete_raw", action="store_false", help="keep the 106 MB originals")
    p.add_argument("--delete-raw", dest="delete_raw", action="store_true", help="remove them after caching (default)")
    p.set_defaults(delete_raw=True)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    ok = True
    if args.dataset in ("eegdenoisenet", "all"):
        if download_eegdenoisenet(args.raw_dir / "eegdenoisenet"):
            logging.info("EEGdenoiseNet is in %s", args.raw_dir / "eegdenoisenet")
        else:
            print_upload_instructions("eegdenoisenet")
            ok = False
    if args.dataset in ("benchmark", "all"):
        raw = args.raw_dir / "benchmark"
        wanted = parse_subjects(args.subjects)
        for s in wanted:
            if s in available_subjects(args.cache_dir):
                continue
            if not download_benchmark([s], raw):
                break  # if one is blocked, the rest will be too
            cache_subject(s, raw, args.cache_dir, delete_raw=args.delete_raw)
        have = available_subjects(args.cache_dir)
        logging.info("%d subjects cached in %s", len(have), args.cache_dir)
        if not set(wanted) <= set(have):
            print_upload_instructions("benchmark")
            ok = False
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
