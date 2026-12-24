"""The app must start without torch, MNE or scikit-learn, and every page must draw."""

import subprocess
import sys

import pytest
from conftest import ROOT

pytest.importorskip("streamlit")
pytest.importorskip("plotly")

from streamlit.testing.v1 import AppTest  # noqa: E402

from app import data_access  # noqa: E402
from ssvep_bench.labels import DENOISER  # noqa: E402

PAGES = ["page_overview", "page_explorer", "page_artifact_demo", "page_stats", "page_about"]
SAMPLE_SUMMARY = ROOT / "results" / "sample_summary.csv"


def test_the_app_does_not_need_the_heavy_packages():
    code = (
        "import sys, importlib\n"
        f"for p in {PAGES!r}: importlib.import_module('app.' + p)\n"
        "bad = [m for m in ('torch', 'mne', 'sklearn', 'matplotlib', 'h5py') if m in sys.modules]\n"
        "sys.exit(', '.join(bad) or 0)"
    )
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_committed_sample_summary_loads():
    if not SAMPLE_SUMMARY.is_file():
        pytest.skip("scripts/export_app_sample.py has not been run")
    table, name = data_access.load_summary(str(SAMPLE_SUMMARY))
    assert name == "sample_summary.csv" and len(table)
    assert {"subject", "decoder", "denoiser", "artifact", "snr_db", "window_s", "accuracy", "itr_bpm"} <= set(table)


def test_the_app_reads_less_than_30_mb():
    assert sum(p.stat().st_size for p in data_access.app_files()) < 30e6


def _run_page(name):
    import importlib

    importlib.import_module(f"app.{name}").render()


@pytest.mark.parametrize("name", PAGES)
def test_page_renders(name):
    if not (ROOT / "results" / "headline.json").is_file() or not (ROOT / "sample" / "sample_trials.npz").is_file():
        pytest.skip("no results to show yet")
    page = AppTest.from_function(_run_page, args=(name,), default_timeout=60).run()
    assert not page.exception, page.exception
    assert page.title


def test_entry_point_runs():
    if not (ROOT / "results" / "headline.json").is_file():
        pytest.skip("no results to show yet")
    assert not AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run().exception


@pytest.mark.parametrize("kind", ["clean", "emg", "mixed", "pop", "eog", "drift"])
def test_demo_page_with_every_artifact_and_denoiser(kind):
    if not (ROOT / "sample" / "sample_trials.npz").is_file():
        pytest.skip("scripts/export_app_sample.py has not been run")
    page = AppTest.from_function(_run_page, args=("page_artifact_demo",), default_timeout=60).run()
    page.selectbox[2].select(kind).run()
    assert not page.exception
    keys = {label: key for key, label in DENOISER.items()}
    offered = [keys[label] for label in page.selectbox[3].options]
    assert {"none", "regression"} <= set(offered) and ("ld_indomain" in offered) == (kind == "mixed")
    for denoiser in offered:
        page.selectbox[3].select(denoiser).run()
        assert not page.exception, (kind, denoiser)
        assert len(page.success) + len(page.error) == 1


def test_the_demo_opens_on_a_trial_that_the_artifact_breaks():
    if not (ROOT / "sample" / "sample_trials.npz").is_file():
        pytest.skip("scripts/export_app_sample.py has not been run")
    page = AppTest.from_function(_run_page, args=("page_artifact_demo",), default_timeout=60).run()
    assert "Without the artifact it was right." in page.error[0].value


def test_numbers_on_the_heatmap_stay_readable():
    from app.theme import ink_on_blue

    assert ink_on_blue(0) == ink_on_blue(0.5) != ink_on_blue(1) == ink_on_blue(1.2)
