import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ssvep_bench.config import OCC_IDX  # noqa: E402
from ssvep_bench.data.benchmark import trials_to_xy  # noqa: E402
from ssvep_bench.decoders.cnn import CNNDecoder, build_cnn  # noqa: E402
from ssvep_bench.preprocessing import long_segment  # noqa: E402


@pytest.mark.parametrize("T", [0.4, 0.6, 1.0])
def test_output_shape(T):
    net = build_cnn(round(T * 250))
    assert net(torch.zeros(3, 1, 9, round(T * 250))).shape == (3, 40)


@pytest.fixture(scope="module")
def small_set(synthetic):
    X, y, _ = trials_to_xy(synthetic[1], range(2))
    return long_segment(X)[:, OCC_IDX, 50:300], y


def test_one_epoch_reduces_the_loss(small_set):
    X, y = small_set
    history = CNNDecoder(T=1.0, epochs=2, batch_size=16).fit(X, y).history
    assert history[1]["train_loss"] < history[0]["train_loss"]


def test_same_seed_same_network(small_set):
    X, y = small_set
    a, b = (CNNDecoder(T=1.0, epochs=1, seed=3, threads=1).fit(X, y).decision_scores(X) for _ in range(2))
    np.testing.assert_allclose(a, b, atol=1e-6)


def test_save_and_load(small_set, tmp_path):
    X, y = small_set
    model = CNNDecoder(T=1.0, epochs=1).fit(X, y, X, y)
    model.save(tmp_path / "cnn.pt")
    again = CNNDecoder(T=1.0).load(tmp_path / "cnn.pt")
    np.testing.assert_allclose(model.decision_scores(X), again.decision_scores(X), atol=1e-6)
