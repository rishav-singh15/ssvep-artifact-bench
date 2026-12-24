import numpy as np
import pytest

from ssvep_bench.config import (
    CH_POSITIONS,
    CLEAN_SNR,
    FREQS,
    KEEP_CH,
    KEEP_NAMES,
    LONG_LEN,
    PHASES,
    SUBJECTS_DEFAULT,
    WINDOW_START,
    ExperimentConfig,
    group_folds,
    load_config,
    parse_subjects,
    save_config,
)


def test_frequencies():
    assert len(np.unique(FREQS)) == 40
    assert FREQS.min() == 8.0 and FREQS.max() == 15.8
    np.testing.assert_allclose(FREQS[:9], [8, 9, 10, 11, 12, 13, 14, 15, 8.2])


def test_neighbouring_frequencies_are_a_quarter_turn_apart():
    order = np.argsort(FREQS)
    steps = np.diff(PHASES[order]) % (2 * np.pi)
    np.testing.assert_allclose(steps, np.pi / 2)


def test_channels_and_timing():
    assert len(KEEP_CH) == len(KEEP_NAMES) == len(set(KEEP_CH)) == 16
    assert (WINDOW_START, LONG_LEN) == (160, 350)


def test_positions_match_mne():
    mne = pytest.importorskip("mne")
    montage = "colin27_1005" if "colin27_1005" in mne.channels.get_builtin_montages() else "standard_1005"
    pos = mne.channels.make_standard_montage(montage).get_positions()["ch_pos"]
    expected = np.array([pos[n] / np.linalg.norm(pos[n]) for n in KEEP_NAMES])
    np.testing.assert_allclose(CH_POSITIONS, expected, atol=2e-3)


@pytest.mark.parametrize("name", ["default", "quick", "smoke"])
def test_yaml_round_trip(tmp_path, name):
    cfg = load_config(f"configs/{name}.yaml")
    save_config(cfg, tmp_path / "again.yaml")
    assert load_config(tmp_path / "again.yaml") == cfg


def test_conditions_merge_overlapping_grids():
    conds = {(c.artifact, c.snr_db): c.windows for c in load_config("configs/default.yaml").conditions()}
    assert set(conds) == {("clean", CLEAN_SNR)} | {("mixed", s) for s in (5, 0, -5, -10)} | {
        (k, 0.0) for k in ("eog", "emg", "pop", "drift")
    }
    assert conds["mixed", 0.0]["cnn"] == (0.4, 0.6, 1.0)  # the CNN only visits two conditions and three windows
    assert "cnn" not in conds["mixed", -5.0]
    assert set(conds["eog", 0.0]) == {"fbcca", "etrca"}


def test_unknown_names_are_rejected():
    with pytest.raises(ValueError, match="unknown denoiser"):
        ExperimentConfig("x", "synthetic", [1], [1.0], ["clean"], [0], ["wavelet"], ["cca"])


def test_parse_subjects():
    assert parse_subjects("1-3,7") == [1, 2, 3, 7]
    assert parse_subjects("all") == SUBJECTS_DEFAULT
    assert parse_subjects([4, 2]) == [4, 2]


def test_folds_cover_everyone_once_and_spread_the_experienced():
    folds = group_folds(SUBJECTS_DEFAULT)
    assert sorted(s for f in folds for s in f) == SUBJECTS_DEFAULT
    assert [len(f) for f in folds] == [7] * 5
    assert all(1 <= sum(s <= 8 for s in f) <= 2 for f in folds)
