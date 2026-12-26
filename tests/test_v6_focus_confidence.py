from pathlib import Path

import pytest


@pytest.fixture
def confidence(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_focus_confidence

    return v6_focus_confidence


def test_missing_low_and_tied_focus(confidence):
    assert confidence.features([0, 0]) is None
    assert confidence.features([0, 200, 0]) is None
    index, features = confidence.features([0, 215, 215])
    assert index == 1 and all(v == 0 for v in features.values())
    i, scores = confidence.features([255, 2, 0, 1])
    assert i == 0 and scores["gap"] == 253
    assert all(0 < v < 1e6 for v in scores.values())
    assert scores == confidence.features([1, 2, 0, 255])[1]


def test_weak_peaks_and_distractors(confidence):
    strong = confidence.features([220, 60])[1]
    weak = confidence.features([90, 60])[1]
    longer = confidence.features([220, 60, 60])[1]
    assert strong["gap"] == longer["gap"]
    assert strong["evidence"] > weak["evidence"]
    assert strong["evidence"] > longer["evidence"]
    assert strong["single"] > longer["single"]


def test_only_probe_scores_set_the_cut(confidence):
    values = [("a", [i + 3, 1], [0, 0]) for i in range(39)]
    values += [("b", [5, 250], [0, 1]), ("a", [60, 60], [1, 0]), ("c", [0], [0])]
    result = confidence.fit(values)
    assert result["arms"]["gap"]["cut"] == 39
    assert result["arms"]["gap"]["unmarked"] == 40
    assert result["arms"]["gap"]["baseline_fires"] == 1
    assert result["arms"]["gap"]["correct_calls"] == 1
    assert result["chosen"] == "gap"
    with pytest.raises(ValueError):
        confidence.fit([("a", [92, 80], [0, 0])])


def test_rejects_unequal_word_counts(confidence):
    with pytest.raises(ValueError):
        confidence.fit([("a", [5, 0, 9], [0, 0])] * 30)
