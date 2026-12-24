import numpy as np

from ssvep_bench.config import FRONT_IDX, OCC_IDX
from ssvep_bench.data.benchmark import trials_to_xy
from ssvep_bench.data.synthetic import make_synthetic_benchmark
from ssvep_bench.decoders.cca import FBCCADecoder
from ssvep_bench.decoders.trca import leave_one_block_out_scores
from ssvep_bench.metrics import accuracy
from ssvep_bench.preprocessing import apply_filter_bank, crop_window, long_segment


def test_shape_dtype_and_amplitude(synthetic):
    assert sorted(synthetic) == [1, 2, 3]
    for x in synthetic.values():
        assert x.shape == (16, 1500, 40, 6) and x.dtype == np.float32 and np.isfinite(x).all()
        assert x[OCC_IDX].std() > x[FRONT_IDX].std()


def test_same_seed_same_brain(synthetic):
    again = make_synthetic_benchmark(n_subjects=1, seed=0)
    np.testing.assert_array_equal(again[1], synthetic[1])
    assert not np.array_equal(make_synthetic_benchmark(n_subjects=1, seed=1)[1], synthetic[1])


def test_decoders_behave_as_expected(synthetic, fb):
    fbcca = {0.2: [], 0.4: [], 1.0: []}
    etrca = []
    for x in synthetic.values():
        X, y, block = trials_to_xy(x, range(6))
        F = apply_filter_bank(long_segment(X)[:, OCC_IDX], fb)
        for T, acc in fbcca.items():
            acc.append(accuracy(y, FBCCADecoder().predict(crop_window(F, T))))
        scores = leave_one_block_out_scores(crop_window(F, 0.4), y, block, ("etrca",))["etrca"]
        etrca.append(accuracy(y, scores.argmax(1)))
    assert np.mean(fbcca[1.0]) > 0.6
    assert np.mean(fbcca[0.2]) < np.mean(fbcca[1.0])
    assert np.mean(etrca) > np.mean(fbcca[0.4])  # calibration pays off when the window is short
