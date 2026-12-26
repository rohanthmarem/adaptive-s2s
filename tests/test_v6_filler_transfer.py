from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def trial(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_filler_transfer

    return v6_filler_transfer


def test_duration_matched_episode_macro_is_not_pooled(trial):
    cases = [("a", "b", "one", "Words"), ("c", "d", "one", "Words"),
             ("e", "f", "two", "Words"), ("g", "h", "two", "Breath")]
    values = np.array([[1.0, 0.2], [0.5, 0.5], [0.1, 0.3], [0.5, 0.7]])
    record = trial.performance(cases, values, values[:, ::-1])
    assert record["Words"]["macro"] == 0.375
    assert record["Words"]["pooled"] == 0.5
    assert record["Words"]["vs_v5"] == -0.25
    assert record["Words"]["ties"] == 1
    assert record["Breath"]["episodes"] == 1 and record["Breath"]["pooled"] == 0
    assert record["Breath"]["delta_ci95"] is None
    with pytest.raises(ValueError):
        trial.performance(cases, values[:-1], values)


def test_center_ticks_account_for_delay_and_real_silence(trial):
    assert trial.available(8).tolist() == [15, 16, 17]
    assert trial.available(0).tolist() == [7, 8, 9]


def test_mandatory_complete_crc_bound_panel(trial, tmp_path):
    directory = tmp_path / "speech"
    directory.mkdir()
    with pytest.raises(ValueError, match="missing"):
        trial.waveforms(tmp_path, ["00001.wav"], {"00001.wav": (0, 10, 9)})
    (directory / "00001.wav").write_bytes(b"not the held clip")
    with pytest.raises(ValueError, match="checksum"):
        trial.waveforms(tmp_path, ["00001.wav"], {"00001.wav": (0, 10, 9)})
