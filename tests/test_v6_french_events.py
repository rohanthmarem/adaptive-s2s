import numpy as np
import pytest

from scripts import v6_french_events as study
from scripts.v6_rhapsodie import Word


def token(start, end, label=False, word="word", speaker="$L1"):
    return Word(start, end, word, speaker, (False, False, label), 0)


def test_exposure_is_overlap_weighted_and_deleted_tail_is_excluded():
    words = [token(0.02, 0.14), token(0.14, 0.16), token(0.16, 0.48)]
    got = study.integrate(words, np.array([0.0, 1.0, 0.8, 0.4, 0.3, 0.5]))
    np.testing.assert_allclose(got, [0.5, 1.0, 0.5])
    with pytest.raises(ValueError):
        study.integrate(words, np.ones(5))
    with pytest.raises(ValueError):
        study.integrate([token(0, 0)], np.ones(1))


def test_same_speaker_lexical_matches_cannot_borrow_or_reuse_controls():
    rows = [
        token(0, 0.1, True),
        token(0.2, 0.4, True),
        token(0.5, 0.6, speaker="$L2"),
        token(0.7, 0.8, word="other"),
        token(1, 1.11, word="Word!"),
        token(1.2, 1.44),
    ]
    assert sorted(study.pairs(rows)) == [(0, 4), (1, 5)]
    assert len(list(study.pairs(rows[:-1]))) == 1
    assert len(list(study.pairs(rows[:4]))) == 0


def test_control_stays_in_recording_and_all_models_share_targets():
    words = [
        token(0, 0.08, True, "euh"),
        token(0.08, 0.16),
        token(0.16, 0.24),
        token(0.24, 0.32, True),
        token(0.32, 0.4),
    ]
    scores = {k: np.array([0.95, 0.2, 0.5, 0.8, 0.15]) for k in study.SPEC["models"]}
    report = study.record(words, scores)
    assert report["n"] == 5 and report["h"] == 2
    assert report["all"]["v5"] == 1 and report["exclude_euh"]["v5"] == 1
    assert report["matched"]["v5"] == 1 and report["pairs"] == 1
    with pytest.raises(ValueError):
        study.record(words, {"v5": np.zeros(5)})


def test_tick_alignment_and_batch_padding_are_causal():
    source = np.arange(98)
    windows = []
    for start, stop in study.windows(len(source)):
        windows.append(np.pad(source[start:stop], (0, 48 - (stop - start))))
    np.testing.assert_array_equal(
        study.flatten(np.array(windows), len(source)), source[2:]
    )
    with pytest.raises(ValueError):
        study.flatten(np.array(windows[:-1]), len(source))


def test_tied_predictions_have_order_invariant_precision_and_one_class_abstains():
    relevance = np.array([True, False, True, False])
    scores = np.array([0.6, 0.6, 0.4, 0.2])
    assert study.ap(relevance, scores) == pytest.approx((0.5 + 2 / 3) / 2)
    assert study.ap(relevance[::-1], scores[::-1]) == pytest.approx(
        study.ap(relevance, scores)
    )
    assert study.ap(relevance, np.ones(4)) == 0.5
    assert study.ap(np.ones(4), scores) is None
