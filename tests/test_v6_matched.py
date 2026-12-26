from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_matched

    return v6_matched


def row(speaker, text, actor, votes=None, corpus="cremad"):
    return {"speaker": speaker, "text": text, "corpus": corpus, "label_idx": actor,
            "soft_target": votes if votes is not None else [float(i == actor) for i in range(8)]}


def test_assignment_is_invariant_to_class_bias_and_order(probe):
    scores = np.array([[1., 3.], [1., 2.]])
    indices = np.array([[0, 1, 1, 0], [1, 0, 0, 1], [0, 1, 0, 1]])
    for matrix in (scores, scores + np.array([[300., -700.]])):
        np.testing.assert_array_equal(probe.assignment(matrix, indices), [1., 1., 0.])
    np.testing.assert_array_equal(probe.assignment(scores * 0, indices), [.5, .5, .5])
    with pytest.raises(ValueError):
        probe.assignment(scores * np.nan, indices)


def test_exact_match_requires_equal_words_corpus_and_speaker(probe):
    rows = [row("a", "yes", 0), row("a", "yes", 4), row("a", "yes", 4),
            row("b", "yes", 1), row("a", "no", 1), row("a", "yes", 1, corpus="ravdess")]
    assert probe.matches(rows, "cremad").tolist() == [[0, 1, 0, 4], [0, 2, 0, 4]]


def test_pairs_use_the_listener_majority_even_when_it_differs_from_actor(probe):
    rows = [row("a", "yes", 0, [.4, .6]), row("a", "yes", 1, [.8, .2]),
            row("a", "yes", 0, [.5, .5])]
    assert probe.matches(rows, "cremad", listener=True).tolist() == [[0, 1, 1, 0]]


def test_check_prediction_identity_before_matching(probe, tmp_path):
    file = tmp_path / "candidate_validation.npz"
    np.savez(file, ids=["y", "x"], calibrated=np.zeros((2, 8)))
    with pytest.raises(ValueError):
        probe.prediction(file, ["x", "y"])
