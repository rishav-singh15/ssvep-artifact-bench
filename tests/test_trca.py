import numpy as np
import pytest

from ssvep_bench.decoders.trca import (
    CrossSubjectETRCA,
    TRCADecoder,
    TRCAStats,
    leave_one_block_out_scores,
    trca_filter,
)
from ssvep_bench.preprocessing import fusion_weights


def _trials(rng, n_blocks=4, noise=0.0, Ns=100, n_bands=2):
    """Every class has its own waveform on nine channels; each trial shifts it by up to one sample."""
    template = np.cumsum(rng.standard_normal((40, 9, Ns + 2)), axis=-1)
    X, y, block = [], [], []
    for b in range(n_blocks):
        for k in range(40):
            j = int(rng.integers(0, 3))
            X.append(template[k, :, j : j + Ns] + noise * rng.standard_normal((9, Ns)))
            y.append(k)
            block.append(b)
    return np.stack([np.array(X)] * n_bands), np.array(y), np.array(block)


def _rayleigh(w, X):
    X = X - X.mean(-1, keepdims=True)
    U = X.sum(0)
    Q = sum(x @ x.T for x in X)
    return (w @ (U @ U.T - Q) @ w) / (w @ Q @ w)


def test_filter_is_unit_norm_and_optimal(rng):
    shared = rng.standard_normal(200)
    X = np.array([[1.0], [0.4], [-0.3]]) * shared + 1.5 * rng.standard_normal((6, 3, 200))
    w = trca_filter(X)
    assert np.linalg.norm(w) == pytest.approx(1)
    best = _rayleigh(w, X)
    directions = rng.standard_normal((20_000, 3))
    assert best >= max(_rayleigh(d, X) for d in directions) - 1e-6


def test_ensemble_gets_everything_right_with_jitter(rng):
    X, y, block = _trials(rng)
    scores = leave_one_block_out_scores(X, y, block, ("etrca", "trca"))
    assert (scores["etrca"].argmax(1) == y).all()


@pytest.mark.parametrize("ensemble", [False, True])
def test_scores_equal_the_definition(rng, ensemble):
    """The fast 9-row projection against a direct Pearson correlation of the filtered signals."""
    X, y, _ = _trials(rng, noise=3.0)
    model = TRCADecoder(ensemble).fit(X[:, 40:], y[40:])
    test = X[:, :5]
    expected = np.zeros((5, 40))
    for b, w_b in enumerate(fusion_weights(2)):
        W, chi = model.filters[b], model.templates[b]
        for i in range(5):
            x = test[b, i] - test[b, i].mean(-1, keepdims=True)
            for k in range(40):
                rows = W if ensemble else W[k : k + 1]
                expected[i, k] += w_b * np.corrcoef((rows @ x).ravel(), (rows @ chi[k]).ravel())[0, 1]
    np.testing.assert_allclose(model.decision_scores(test), expected, atol=1e-9)


def test_block_rotation_equals_fitting_five_times(rng):
    X, y, block = _trials(rng, noise=3.0)
    fast = leave_one_block_out_scores(X, y, block, ("etrca",))["etrca"]
    for b in range(4):
        slow = TRCADecoder(True).fit(X[:, block != b], y[block != b]).decision_scores(X[:, block == b])
        np.testing.assert_allclose(fast[block == b], slow, atol=1e-9)


def test_taking_a_subject_out_equals_never_adding_them(rng):
    parts = {s: _trials(rng, noise=2.0) for s in (1, 2, 3)}
    stats = {s: TRCAStats.from_trials(X, y, [s]) for s, (X, y, _) in parts.items()}
    pool = stats[1] + stats[2] + stats[3]
    a = CrossSubjectETRCA().fit_pool(pool.without(stats[2]), test_subject=2)
    b = CrossSubjectETRCA().fit(
        np.concatenate([parts[1][0], parts[3][0]], axis=1),
        np.concatenate([parts[1][1], parts[3][1]]),
        np.repeat([1, 3], 160),
        test_subject=2,
    )
    assert a.train_subjects == b.train_subjects == {1, 3}
    X = parts[2][0]
    np.testing.assert_allclose(a.decision_scores(X), b.decision_scores(X), atol=1e-8)


def test_cross_subject_model_refuses_the_test_subject(rng):
    X, y, _ = _trials(rng)
    with pytest.raises(ValueError, match="leakage"):
        CrossSubjectETRCA().fit(X, y, np.repeat([4, 5], 80), test_subject=5)
    with pytest.raises(ValueError, match="leakage"):
        CrossSubjectETRCA().fit_pool(TRCAStats.from_trials(X, y, [4, 5]), test_subject=4)
    with pytest.raises(ValueError, match="whose data"):
        CrossSubjectETRCA().fit_pool(TRCAStats.from_trials(X, y), test_subject=4)


def test_one_trial_per_class_is_not_enough(rng):
    X, y, _ = _trials(rng, n_blocks=1)
    with pytest.raises(ValueError, match="at least two"):
        TRCADecoder().fit(X, y)


def test_flat_input_scores_zero_instead_of_nan(rng):
    X, y, _ = _trials(rng)
    model = TRCADecoder(True).fit(X, y)
    assert np.all(model.decision_scores(np.zeros((2, 3, 9, 100))) == 0)
    silent = TRCADecoder(True).fit(np.zeros_like(X), y)
    assert np.all(silent.decision_scores(X) == 0)
