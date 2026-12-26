from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from scripts import v6_listener_conversation
    return v6_listener_conversation


def test_only_free_conversation_is_used_and_score_follows_the_annotation_window(bench):
    assert bench.free(["c-m1", "c-c3", "p-c1", "n-c2-m1_3", "c-r1"]) == ["c-c3", "p-c1"]
    marked = {"P": [0.14], "%": [0.3], "#": []}
    predictions = {"example": np.array([40, 51, 12, 21])}
    words = [["a", 0, 5], ["b", 5, 10], ["c", 10, 15], ["d", 15, 20]]
    scores, report = bench.score(words, predictions, marked)
    assert scores["example"] == 1
    assert report["active"] == 3
    assert report["aligned"] == report["marks"] == 1
    assert scores["prevalence"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        bench.score(words[:-1], predictions, marked)


def test_rotation_moves_word_scores_within_the_same_recording(bench):
    class Mock:
        def predict(self, tokens, times, h):
            assert len(h) == 9
            return np.array([9, 31, 0], np.uint8)

    decoded = [["hello", 0, 2], ["there", 3, 5], ["ok", 6, 10]]
    result = bench.projections({"listeners": Mock()}, decoded, np.zeros((11, 4)))
    assert result["duration"].tolist() == [2, 2, 4]
    assert result[bench.SHUFFLE].tolist() == [0, 9, 31]
    assert result["listeners"].tolist() == [9, 31, 0]
