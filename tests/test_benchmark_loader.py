import numpy as np
import pytest
from conftest import CACHE, ROOT
from scipy.io import savemat

from ssvep_bench.config import KEEP_CH, KEEP_NAMES
from ssvep_bench.data.benchmark import (
    available_subjects,
    cache_subject,
    load_subject,
    load_subject_mat,
    read_loc_labels,
    trials_to_xy,
)

LOC = ROOT / "data" / "raw" / "benchmark" / "64-channels.loc"


def _fake_recording(blocks: int = 1) -> np.ndarray:
    """Every sample holds its own channel number."""
    return np.broadcast_to(np.arange(64.0)[:, None, None, None], (64, 1500, 40, blocks)).copy()


def test_crop_picks_the_right_channels(tmp_path):
    savemat(tmp_path / "S01.mat", {"data": _fake_recording()})
    x = load_subject_mat(tmp_path / "S01.mat")
    assert x.shape == (16, 1500, 40, 1) and x.dtype == np.float32
    np.testing.assert_array_equal(x[:, 0, 0, 0], KEEP_CH)


def test_matlab_73_files_come_out_the_same_way_round(tmp_path):
    h5py = pytest.importorskip("h5py")
    data = np.random.default_rng(0).standard_normal((64, 1500, 40, 1)).astype(np.float32)
    path = tmp_path / "S02.mat"
    with h5py.File(path, "w", userblock_size=512) as f:
        f["data"] = data.transpose(3, 2, 1, 0)  # MATLAB stores the axes reversed
    header = b"MATLAB 7.3 MAT-file, made for a test".ljust(116) + b" " * 8 + b"\x00\x02IM"
    with open(path, "r+b") as f:
        f.write(header)
    np.testing.assert_array_equal(load_subject_mat(path), data[list(KEEP_CH)])


def test_cache_round_trip_and_raw_removal(tmp_path):
    savemat(tmp_path / "S7.mat", {"data": _fake_recording()})
    cache_subject(7, tmp_path, tmp_path / "cache", delete_raw=True)
    assert not (tmp_path / "S7.mat").exists()
    assert available_subjects(tmp_path / "cache") == [7]
    np.testing.assert_array_equal(load_subject(7, tmp_path / "cache")[:, 0, 0, 0], KEEP_CH)


def test_trials_keep_their_labels():
    data = np.zeros((16, 1500, 40, 6), dtype=np.float32)
    data += np.arange(40)[None, None, :, None] + 100 * np.arange(6)[None, None, None, :]
    X, y, block = trials_to_xy(data, range(6))
    assert X.shape == (240, 16, 1500)
    np.testing.assert_array_equal(X[:, 0, 0], y + 100 * block)


def test_channel_indices_match_loc():
    if not LOC.is_file():
        pytest.skip("64-channels.loc has not been downloaded")
    labels = [name.upper() for name in read_loc_labels(LOC)]
    assert [labels[i] for i in KEEP_CH] == [n.upper() for n in KEEP_NAMES]


@pytest.mark.real
def test_cached_subjects_are_whole():
    subjects = available_subjects(CACHE)
    if len(subjects) < 5:
        pytest.skip("fewer than 5 real subjects are cached")
    for s in subjects:
        x = load_subject(s, CACHE)
        assert x.shape == (16, 1500, 40, 6) and np.isfinite(x).all()
        assert 1 < np.median(x[:9].std(axis=1)) < 100  # a typical trial, in microvolts
