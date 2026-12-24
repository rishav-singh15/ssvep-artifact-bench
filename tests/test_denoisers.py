import builtins
import inspect
import json

import numpy as np
import pytest

from ssvep_bench.config import FRONT_IDX, OCC_IDX
from ssvep_bench.data.artifacts import inject_trials
from ssvep_bench.denoisers import ICADenoiser, NoDenoiser, RegressionDenoiser, learned, make_denoiser
from ssvep_bench.denoisers.learned import (
    LearnedDenoiser,
    assert_no_leakage,
    edn_sampler,
    find_model,
    indomain_sampler,
    pad_segment,
    save_model,
    train_mlp,
)

needs_torch = pytest.mark.skipif(not learned.torch_available(), reason="torch is not installed")


def _brainlike(rng, n=40):
    """Sixteen channels that share a few sources, a little like volume conduction."""
    mix = rng.standard_normal((16, 12))
    return np.einsum("cs,nst->nct", mix, rng.standard_normal((n, 12, 350)))


def test_no_denoiser_takes_no_labels():
    for cls in (NoDenoiser, RegressionDenoiser, ICADenoiser, LearnedDenoiser):
        assert list(inspect.signature(cls.fit).parameters) == ["self", "X_unlabelled"], cls
        assert list(inspect.signature(cls.transform).parameters) == ["self", "X"], cls


def test_none_hands_over_the_decoding_channels(rng):
    X = _brainlike(rng, 3)
    np.testing.assert_array_equal(NoDenoiser().fit(X).transform(X), X[:, OCC_IDX])


def test_regression_removes_what_the_forehead_shares(rng):
    blink = np.cumsum(rng.standard_normal((5, 350)), axis=1)
    X = 0.1 * rng.standard_normal((5, 16, 350))
    X[:, FRONT_IDX] += blink[:, None] * np.array([0.5, 1, 0.5, 0.4, 0.4])[:, None]
    X[:, OCC_IDX] += 0.2 * blink[:, None]
    before = NoDenoiser().transform(X)
    after = RegressionDenoiser().fit(X).transform(X)
    corr = lambda a: max(abs(np.corrcoef(a[i, c], blink[i])[0, 1]) for i in range(5) for c in range(9))  # noqa: E731
    assert corr(before) > 0.9
    assert corr(after) < 0.1


def test_regression_leaves_unrelated_signal_almost_alone(rng):
    X = rng.standard_normal((20, 16, 350))
    out = RegressionDenoiser().transform(X)
    assert np.mean((out - X[:, OCC_IDX]) ** 2) < 0.05  # five regressors explain about 5/350 by chance


def test_ica_finds_and_removes_a_blink(rng, pools):
    X = _brainlike(rng, 60)
    blink = pools.eog[:60, 75:425] / pools.eog[:60, 75:425].std()
    topography = np.concatenate([np.full(9, 0.8), [6, 8, 6, 5, 5], [1, 1]])
    noisy = X + topography[None, :, None] * blink[:, None]
    ica = ICADenoiser(seed=0, use_pop_rule=False).fit(noisy)
    out = ica.transform(noisy)
    clean = X[:, OCC_IDX] - X[:, OCC_IDX].mean(-1, keepdims=True)
    assert ica.info["n_ocular"] >= 1
    assert out.shape == (60, 9, 350)
    assert np.mean((out - clean) ** 2) < 0.5 * np.mean((noisy[:, OCC_IDX] - clean) ** 2)


def test_ica_survives_a_dead_electrode(rng):
    X = rng.laplace(size=(60, 16, 350))
    X[:, 4] = 0.0  # PO4 has fallen off
    ica = ICADenoiser(seed=0, use_pop_rule=False).fit(X)
    out = ica.transform(X)
    assert np.isfinite(out).all() and np.abs(out[:, 4]).max() < 1e-6
    assert len(ica._fit_state["unmixing"]) == 15


def test_ica_pop_rule_is_the_only_difference_between_the_two_versions(rng, pools):
    X = _brainlike(rng, 60)
    noisy, _ = inject_trials(X, np.arange(60) % 40, np.zeros(60, int), 1, "mixed", -10, pools, seed=0)
    planned = ICADenoiser(seed=0).fit(noisy)
    without = planned.with_pop_rule(False)
    assert (planned.name, without.name) == ("ica", "ica_nopop")
    assert without.info["n_rejected"] <= planned.info["n_rejected"]
    np.testing.assert_allclose(without.projection, ICADenoiser(seed=0, use_pop_rule=False).fit(noisy).projection)
    np.testing.assert_allclose(planned.projection, without.with_pop_rule(True).projection)


def test_padding_is_undone():
    x = np.random.default_rng(0).standard_normal((3, 350))
    np.testing.assert_array_equal(pad_segment(x)[:, 75:425], x)


def _edn_pools(rng, pools):
    from dataclasses import replace

    return replace(pools, eeg_clean=np.cumsum(rng.standard_normal((50, 500)), axis=1).astype(np.float32))


def test_samplers_return_matching_pairs(rng, pools):
    noisy, clean = edn_sampler(_edn_pools(rng, pools))(20, rng)
    assert noisy.shape == clean.shape == (20, 500)
    trials = _brainlike(rng, 10)
    noisy, clean = indomain_sampler(trials, pools)(12, rng)
    assert noisy.shape == clean.shape == (12, 500)
    assert np.isfinite(noisy).all() and not np.allclose(noisy, clean)


@needs_torch
def test_unet_trains_saves_and_cleans(rng, pools, tmp_path):
    from ssvep_bench.denoisers.learned import train_unet

    sampler = edn_sampler(_edn_pools(rng, pools))
    net, record = train_unet(sampler, sampler, n_segments=256, epochs=2, batch_size=32, n_val=64)
    assert record["history"][-1]["train_loss"] < record["history"][0]["train_loss"]
    save_model(tmp_path / "ld_edn.pt", net, {"train_subjects": []} | record)
    assert (tmp_path / "ld_edn.pt").stat().st_size < 1_000_000
    X = 6 * _brainlike(rng, 4)
    model = make_denoiser("ld_edn", test_subject=1, models_dir=tmp_path)
    out = model.fit(X).transform(X)
    assert out.shape == (4, 9, 350) and np.isfinite(out).all()
    np.testing.assert_allclose(model.transform(10 * X), 10 * out, rtol=1e-3, atol=1e-3)  # any amplifier gain


def test_mlp_steps_in_when_torch_is_missing(rng, pools, tmp_path, monkeypatch):
    real_import = builtins.__import__

    def no_torch(name, *args, **kwargs):
        if name == "torch" or name.startswith("torch."):
            raise ImportError("pretend torch is not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_torch)
    assert not learned.torch_available()
    weights = train_mlp(edn_sampler(_edn_pools(rng, pools)), n_segments=200, max_iter=2)
    save_model(tmp_path / "ld_edn.npz", weights, {"train_subjects": []})
    model = make_denoiser("ld_edn", test_subject=1, models_dir=tmp_path)
    assert model.backend == "mlp"
    out = model.transform(_brainlike(rng, 3))
    assert out.shape == (3, 9, 350) and np.isfinite(out).all()


def _fake_model(folder, name, **record):
    np.savez(folder / f"{name}.npz", W0=np.eye(250), b0=np.zeros(250))
    (folder / f"{name}.json").write_text(json.dumps(record))


def test_the_right_fold_is_picked_and_the_wrong_one_refused(tmp_path):
    _fake_model(tmp_path, "ld_indomain_fold0", train_subjects=[2, 4], test_subjects=[1, 3])
    _fake_model(tmp_path, "ld_indomain_fold1", train_subjects=[1, 3], test_subjects=[2, 4])
    assert find_model("ld_indomain", 4, tmp_path).stem == "ld_indomain_fold1"
    assert find_model("ld_indomain", 9, tmp_path) is None
    make_denoiser("ld_indomain", test_subject=3, models_dir=tmp_path)
    with pytest.raises(RuntimeError, match="leakage"):
        assert_no_leakage(LearnedDenoiser(tmp_path / "ld_indomain_fold0.npz"), 2)


def test_a_sidecar_that_contradicts_itself_stops_the_run(tmp_path):
    """Listed as held out and as trained on: believe the worse of the two."""
    _fake_model(tmp_path, "ld_indomain_fold0", train_subjects=[1, 2], test_subjects=[1])
    with pytest.raises(RuntimeError, match="leakage"):
        make_denoiser("ld_indomain", test_subject=1, models_dir=tmp_path)


def test_a_model_without_a_sidecar_is_refused(tmp_path):
    np.savez(tmp_path / "ld_edn.npz", W0=np.eye(250), b0=np.zeros(250))
    with pytest.raises(FileNotFoundError, match="no record"):
        LearnedDenoiser(tmp_path / "ld_edn.npz")
