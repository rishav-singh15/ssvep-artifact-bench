"""The tests that matter most: nobody's own data may reach a model that claims to be calibration-free."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from ssvep_bench import evaluation
from ssvep_bench.config import ExperimentConfig, SubGrid
from ssvep_bench.decoders.trca import CrossSubjectETRCA
from ssvep_bench.evaluation import (
    Context,
    SyntheticBenchmark,
    build_xs_pool,
    estimate_seconds,
    evaluate_subject,
    models_for,
    reduce_to_budget,
    run_experiment,
    summarise,
)

COLUMNS = [
    "subject", "block", "target", "decoder", "denoiser", "artifact", "snr_db", "window_s", "rep",
    "pred", "correct", "score_margin", "protocol", "components",
]  # fmt: skip


@pytest.fixture(scope="module")
def cfg():
    return ExperimentConfig(
        name="unit",
        data_mode="synthetic",
        subjects=[1, 2, 3],
        windows_s=[0.4],
        artifact_types=["clean", "mixed"],
        snr_db=[0.0],
        denoisers=["none", "regression"],
        decoders=["fbcca", "etrca", "xs_etrca"],
        n_jobs=1,
    )


@pytest.fixture(scope="module")
def run(cfg, synthetic, pools, fb, tmp_path_factory):
    """One small run on three synthetic subjects, with every cross-subject fit written down."""
    out = tmp_path_factory.mktemp("results")
    seen = []
    original = CrossSubjectETRCA.fit_pool

    def spy(self, stats, test_subject):
        seen.append((test_subject, set(stats.subjects)))
        return original(self, stats, test_subject)

    CrossSubjectETRCA.fit_pool = spy
    try:
        pred = run_experiment(replace(cfg, output_dir=str(out)), SyntheticBenchmark(synthetic), pools, fb)
    finally:
        CrossSubjectETRCA.fit_pool = original
    return pred, out, seen


def test_no_fit_ever_sees_the_test_subject(run):
    _, _, seen = run
    assert {s for s, _ in seen} == {1, 2, 3}
    for test_subject, trained_on in seen:
        assert trained_on == {1, 2, 3} - {test_subject}


def test_changing_the_test_subject_does_not_change_their_model(cfg, synthetic, pools, fb):
    """The strong version: replace a person by noise, and the model made for them stays the same."""
    noise = np.random.default_rng(0).standard_normal(synthetic[2].shape).astype(np.float32) * 50
    models = []
    for data in (synthetic, synthetic | {2: noise}):
        source = SyntheticBenchmark(data)
        ctx = Context(cfg, source, pools, fb, ["none"], models_dir=None)
        ctx.xs_pool = build_xs_pool(source, [1, 2, 3], fb, [0.4])
        models.append(models_for(ctx, 2).xs[0.4])
    np.testing.assert_allclose(models[0].filters, models[1].filters, atol=1e-8)
    np.testing.assert_allclose(models[0].templates, models[1].templates, atol=1e-8)


def test_schema(run, cfg):
    pred, _, _ = run
    assert list(pred.columns) == COLUMNS
    assert len(pred) == 3 * 240 * 2 * 2 * 3  # subjects x trials x conditions x denoisers x decoders
    assert set(pred["protocol"][pred["decoder"] == "etrca"]) == {"within_lobo"}
    assert set(pred["protocol"][pred["decoder"] != "etrca"]) == {"loso"}


def test_summary_has_one_row_per_subject_and_condition(run):
    pred, out, _ = run
    summary = summarise(pred)
    assert len(summary) == 3 * 2 * 2 * 3
    assert (summary["n_trials"] == 240).all()
    assert not summary.duplicated(["subject", "decoder", "denoiser", "artifact", "snr_db", "window_s"]).any()
    from_disk = pd.read_csv(out / "summary_unit.csv")
    np.testing.assert_allclose(from_disk["accuracy"], summary["accuracy"], rtol=1e-4)


def test_everything_is_written_and_labelled(run):
    _, out, _ = run
    entry = json.loads((out / "run_manifest.json").read_text())["unit"]
    assert entry["artifact_source"] == "synthetic" and entry["n_subjects"] == 3 and entry["reductions"] == []
    audit = pd.read_csv(out / "signal_audit_unit.csv").set_index(["artifact", "denoiser"])
    assert set(audit.index) == {("clean", "regression"), ("mixed", "none"), ("mixed", "regression")}
    np.testing.assert_allclose(audit.loc["mixed", "snr_added_db"], 0.0, atol=0.01)  # the label is the truth


def test_two_runs_agree_to_the_last_bit(run, cfg, synthetic, pools, fb):
    pred, _, _ = run
    again = run_experiment(cfg, SyntheticBenchmark(synthetic), pools, fb, save=False)
    pd.testing.assert_frame_equal(pred, again)


def test_an_interrupted_run_resumes(run, cfg, synthetic, pools, fb, monkeypatch):
    pred, out, _ = run
    next((out / ".parts").glob("*/S03.parquet")).unlink()
    recomputed = []
    original = evaluation.evaluate_subject
    monkeypatch.setattr(evaluation, "evaluate_subject", lambda ctx, s: recomputed.append(s) or original(ctx, s))
    again = run_experiment(replace(cfg, output_dir=str(out)), SyntheticBenchmark(synthetic), pools, fb)
    assert recomputed == [3]
    pd.testing.assert_frame_equal(pred, again)


def test_a_model_trained_on_the_test_subject_stops_the_run(cfg, synthetic, pools, fb, tmp_path):
    np.savez(tmp_path / "ld_edn.npz", W0=np.eye(250), b0=np.zeros(250))
    (tmp_path / "ld_edn.json").write_text(json.dumps({"train_subjects": [1], "test_subjects": "all"}))
    ctx = Context(replace(cfg, decoders=["fbcca"]), SyntheticBenchmark(synthetic), pools, fb, ["ld_edn"], tmp_path)
    with pytest.raises(RuntimeError, match="leakage"):
        evaluate_subject(ctx, 1)


def test_reductions_come_in_the_agreed_order():
    base = ExperimentConfig(
        "x", "real", list(range(1, 36)), [1.0], ["mixed"], [0.0, -10.0], ["none"], ["trca", "fbcca"],
        time_budget_min=1.0, ablation=[SubGrid(["eog"], [0.0], ["fbcca"])],
    )  # fmt: skip
    seconds = {("mixed", s, stage): 1.0 for s in (0.0, -10.0) for stage in ("inject", "cca", "trca")}
    seconds["eog", 0.0, "cca"] = 1.0
    assert estimate_seconds(base, seconds) == 7
    cfg, subjects, notes = reduce_to_budget(base, base.subjects, seconds)
    assert cfg.snr_db == [0.0] and cfg.decoders == ["fbcca"] and len(subjects) == 35  # 3 s x 34 / 2 = 51 s
    assert [n.split()[1] for n in notes] == ["snr_db=-10", "the"]
    _, subjects, notes = reduce_to_budget(replace(base, time_budget_min=0.1), base.subjects, seconds)
    assert len(subjects) == 20 and len(notes) == 3
    _, _, notes = reduce_to_budget(replace(base, time_budget_min=100), base.subjects, seconds)
    assert notes == []


@pytest.mark.parametrize("study", ["sanity", "simple", "where", "harmonics", "training"])
def test_side_studies_run_on_synthetic_data(study, synthetic, pools, fb, tmp_path):
    """They are scripts, but the numbers they write are quoted, so they get a test as well."""
    import importlib.util
    from types import SimpleNamespace

    from conftest import ROOT

    spec = importlib.util.spec_from_file_location("run_ablations", ROOT / "scripts" / "run_ablations.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    args = SimpleNamespace(models_dir=tmp_path)  # no trained networks here, so the learned denoisers sit out
    table = getattr(module, study)(SyntheticBenchmark(synthetic), pools, fb, args)
    assert set(table["subject"]) == {1, 2, 3}
    values = table["amplitude_kept" if study == "harmonics" else "accuracy"]
    assert values.between(0, 1.5).all()
    if study == "where":
        mean = table[table["snr_db"] == 0].groupby(["artifact", "calibration", "live"])["accuracy"].mean()
        assert mean["mixed", "clean", "noisy"] >= mean["mixed", "noisy", "noisy"]
        assert mean["pop", "clean", "clean"] == mean["emg", "clean", "clean"]  # no artifact is no artifact


def test_a_denoiser_from_outside_the_package(cfg, synthetic, pools, fb, monkeypatch, tmp_path):
    from conftest import ROOT

    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    mine = "my_denoiser:LowPass"
    pred = run_experiment(
        replace(cfg, denoisers=["none", mine], decoders=["etrca"], subjects=[1], artifact_types=["mixed"]),
        SyntheticBenchmark(synthetic), pools, fb, save=False,
    )  # fmt: skip
    assert set(pred["denoiser"]) == {"none", mine}

    (tmp_path / "half_done.py").write_text(
        "class Broken:\n    def fit(self, X): return self\n    def transform(self, X): return X\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(ValueError, match="9 decoding channels"):
        run_experiment(
            replace(cfg, denoisers=["half_done:Broken"], decoders=["etrca"], subjects=[1]),
            SyntheticBenchmark(synthetic), pools, fb, save=False,
        )  # fmt: skip
