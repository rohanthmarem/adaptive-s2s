from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def fitting(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_alignment_fit

    return v6_alignment_fit


def test_frames_keep_tick_boundaries_and_incomplete_targets_masked(fitting):
    labels = fitting.reshape_labels(np.arange(11), 3)
    assert labels.tolist() == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, -1]]
    assert fitting.reshape_labels(np.arange(15), 3).tolist() == np.arange(12).reshape(3, 4).tolist()
    with pytest.raises(ValueError):
        fitting.reshape_labels(np.ones(5), 3)


def test_unaligned_examples_count_as_full_clip_errors(fitting):
    rows = [
        {"words": ["test"], "team": "a", "samples": 16000, "reference": [[.1, .4]]},
        {"words": ["it"], "team": "b", "samples": 16000, "reference": [[.2, .3]]},
    ]
    report = fitting.measure(rows, [[(.2, .4)], None])
    assert report["failed"] == 1
    assert report["mean_ms"] == pytest.approx(525)
    assert report["words"] == 2
    with pytest.raises(ValueError):
        fitting.measure(rows, [[(.2, .4), (.4, .7)], None])


def test_teacher_outputs_do_not_enter_validation(fitting):
    records = [{"kind": "ami", "split": "train"}, {"kind": "expresso", "split": "train"},
               {"kind": "ami", "split": "validation"}]
    assert fitting.training_rows(records, "joint") == records[:2]
    assert fitting.training_rows(records, "ami") == records[:1]
    assert fitting.training_rows(records, "expresso") == records[1:2]
    with pytest.raises(ValueError):
        fitting.training_rows(records, "autoselect")


def test_timing_controls_have_identical_support_and_no_word_reordering(fitting):
    row = {"samples": 16000, "words": ["the", "a"], "team": "A", "reference": [[0., .75], [.75, 1.]]}
    assert fitting.measure([row], [fitting.proportional(row, True)])["mean_ms"] == 0.
    assert fitting.measure([row], [fitting.proportional(row, False)])["mean_ms"] == 125.
    with pytest.raises(ValueError):
        fitting.measure([row], [[[0., .8], [.7, 1.]]])
