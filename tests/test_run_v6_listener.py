import numpy as np
import pytest

from scripts import run_v6_listener as study


def test_annotation_gate_requires_disjoint_speakers_and_recordings():
    records = {
        "train": [{"actor": "tea", "file_name": "f1", "emotion_expressed": "joy"}],
        "dev": [{"actor": "lee", "file_name": "f2", "emotion_expressed": "surprise"}],
        "test": [{"actor": "sam", "file_name": "f3", "emotion_expressed": "sadness"}],
    }
    files = ["f3", "f2", "f1"]
    assert study.assign(files, records) == (["f2", "f1"], [False, True], [7, 3])
    for key in ("actor", "file_name"):
        bad = records | {"test": [records["test"][0] | {key: records["dev"][0][key]}]}
        with pytest.raises(ValueError):
            study.assign(files, bad)
    with pytest.raises(ValueError):
        study.assign(files + ["f4"], records)


def test_excludes_held_italian_rows_and_preserves_interleaved_frames():
    files = ["a", "b", "c", "d"]
    counts = np.array([2, 4, 1, 2])
    x = np.repeat(np.arange(4, dtype=np.float32), 4 * counts)
    frames = np.repeat(x[:, None], 42, 1)
    a, b = study.select(files, counts, frames, {"b", "d"})
    np.testing.assert_array_equal(a, [4, 2])
    assert b.shape == (24, 42) and b.dtype == np.int8
    np.testing.assert_array_equal(b[:, 0], np.repeat([32, 95], [16, 8]))
    with pytest.raises(ValueError):
        study.select(files, counts, frames[1:], {"b", "d"})


def test_validation_selection_checks_all_epochs_and_losses():
    total = 3
    fixed = {"temperature": 1.2, "listener_weight": 0.67, "bias": [0.0] * 8}
    checks = [{"loss": x, "calibration": fixed} for x in (1.23, 1.21, 1.24)]
    record = {"grid": checks, "selected": 1}
    assert study.verify_selection(record, checks, total) == 1
    for bad in [
        record | {"selected": 2},
        record | {"grid": checks[1:]},
        record | {"grid": [checks[0] | {"loss": 1.26}, *checks[1:]]},
    ]:
        with pytest.raises(ValueError):
            study.verify_selection(bad, checks, total)
    with pytest.raises(ValueError):
        study.verify_selection(record, checks[:-1], total)
