from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def lex(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_lexical
    return v6_lexical


def test_known_word_boundaries_exclude_overlap_short_and_edge_words(lex):
    items = [(0.61, 0.8, "word", "a", "early"), (0.8, 0.99, "word", "a", "yes"),
             (1, 1.4, "word", "a", "this"), (1.13, 1.27, "word", "b", "that"),
             (1.5, 1.61, "word", "b", "short"), (2.23, 2.57, "word", "b", "yeah"),
             (4.87, 5.16, "word", "a", "later"), (6.0, 6.4, "word", "a", "right")]
    assert list(lex.word_ticks(items, [0, 64])) == [
        (0, 2, 4, "yes"), (0, 20, 24, "yeah"), (1, 3, 8, "right")
    ]


def test_balanced_scores_and_vocabulary_are_independent_of_evaluation_frequencies(lex):
    assert lex.vocabulary(["yes", "yes", "and", "no"], 2) == ["yes", "and"]
    scores = np.array([[4, 3], [4, 1], [1, 3], [4, 2]])
    report = lex.metrics(np.array([0, 0, 0, 1]), scores, np.array(["a", "a", "b", "b"]))
    assert report["macro"] == pytest.approx(1/3)
    assert report["top1"] == 0.5 and report["top5"] == 1


def test_temporal_histograms_have_no_dependency_on_other_tokens(lex):
    codes = np.array([[[0], [1], [2], [1], [1], [0]]])
    first = lex.features(codes, [(0, 1, 4)], size=3)
    assert first.shape == (1, 9)
    np.testing.assert_allclose(first, [[0, 1, 0, 0, 2/3, 1/3, 0, 1, 0]])
    codes[0, 0, 0] = codes[0, 4:, 0] = 2
    np.testing.assert_allclose(first, lex.features(codes, [(0, 1, 4)], size=3))
    states = np.eye(3)[codes[:, :, 0]]
    np.testing.assert_allclose(first, lex.features(states, [(0, 1, 4)]))
    with pytest.raises(ValueError):
        lex.features(codes, [(0, 1, 7)], size=3)


def test_clustered_intervals_on_the_same_words_and_teams(lex):
    labels = np.array([1, 0, 1, 1, 0, 0])
    teams = np.array(["a", "a", "b", "b", "c", "c"])
    report = {
        "v5": lex.metrics(labels, np.eye(2)[1 - labels], teams),
        "learner": lex.metrics(labels, np.eye(2)[labels], teams),
    }
    lex.paired(report, labels, teams)
    assert report["learner"]["delta_v5_ci95"] == [1.0, 1.0]
    assert report["learner"]["ci95"] == [1.0, 1.0]
    assert report["v5"]["delta_v5_ci95"] == [0, 0]


def test_secondary_word_probe_skips_training_targets(lex):
    words = ["hi"] * 10 + ["a"] * 5 + ["b"] * 5 + ["more"] * 3 + ["less"]
    assert lex.vocabulary(words, 2, offset=2) == ["b", "more"]
    with pytest.raises(ValueError):
        lex.vocabulary(words, 2, offset=-1)
    with pytest.raises(ValueError):
        lex.vocabulary(words, 2, offset=4)
