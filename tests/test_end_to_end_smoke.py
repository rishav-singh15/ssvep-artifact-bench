"""The whole chain on synthetic data, through the command line, the way a new user would meet it."""

import json
import subprocess
import sys
import time

import pandas as pd
from conftest import ROOT


def test_smoke_run_from_the_command_line(tmp_path):
    start = time.time()
    done = subprocess.run(
        [sys.executable, "scripts/run_benchmark.py", "--config", "configs/smoke.yaml", "--output-dir", str(tmp_path), "--with-stats"],
        cwd=ROOT, capture_output=True, text=True, timeout=300,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr[-2000:]
    assert time.time() - start < 120

    summary = pd.read_csv(tmp_path / "summary_smoke.csv")
    clean = summary[(summary["artifact"] == "clean") & (summary["denoiser"] == "none") & (summary["window_s"] == 1.0)]
    assert clean[clean["decoder"] == "fbcca"]["accuracy"].mean() > 0.6
    head = json.loads((tmp_path / "headline.json").read_text())
    assert head["run"] == "smoke" and head["n_subjects"] == 3
    for name in ("stats_denoise_effect.csv", "stats_calibration_gap.csv", "summary_ci.csv"):
        assert len(pd.read_csv(tmp_path / name))
