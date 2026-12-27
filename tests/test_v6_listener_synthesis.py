import pytest

from scripts.v6_listener_synthesis import aligned, original_scores


def test_keep_missing_target_and_exact_original_alignment():
    table = {"target_asr": {"a": 1, "b": None}}
    assert aligned(table, [24, 79]) == {"a": 79, "b": None}
    with pytest.raises(ValueError):
        aligned({"target_asr": {"a": -1, "b": 0}}, [24, 79])
    with pytest.raises(ValueError):
        aligned({"target_asr": {"a": 2, "b": 0}}, [24, 79])


def test_verify_every_original_score_including_untargeted_words():
    words = [
        {"text": "Hello", "start": 0.2, "end": 0.8, "prob": 0.9},
        {"text": "there", "start": 0.8, "end": 1.2, "prob": 0.9},
    ]
    saved = [
        {"text": "Hello", "start": 0.2, "end": 0.8, "focus_id": 2},
        {"text": "there", "start": 0.8, "end": 1.2, "focus_id": None},
    ]
    original_scores(words, saved, [2, None])
    with pytest.raises(ValueError):
        original_scores(words, saved, [3, None])
    with pytest.raises(ValueError):
        original_scores(words, saved[::-1], [2, None])
    with pytest.raises(ValueError):
        original_scores(words, saved, [2, 0])
