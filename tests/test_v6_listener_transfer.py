import numpy as np
import pytest

from scripts.v6_listener_transfer import alert, compare_previous


def test_strict_cut_counts_only_the_top_word_within_annotation_coverage():
    y = np.array([0, 0, 1])
    active = np.array([False, True, True])
    values = [250, 70, 120]
    assert alert(values, 50, active, y) == (1, 1, 0, 0)
    assert alert(values, 49, active, y) == (1, 1, 1, 1)
    assert alert([250, 138, 20], 49, active, y) == (1, 1, 1, 0)
    assert alert([250, 0, 80], 10, active, y) == (1, 0, 0, 0)
    assert alert([250, 0, 80], 10, y > 0, y) == (0, 0, 0, 0)
    with pytest.raises(ValueError):
        alert([250, 1], 10, active, y)


def test_previous_masks_and_all_preexisting_heads_must_match():
    coverage = {"a": {"positives": 1, "decoded": 3}}
    original = {
        "coverage": coverage,
        "transfer": {"per_recording": {"a": {"listeners": 0.8}}},
    }
    scores = {"a": {"listeners": 0.8, "timing": 0.6}}
    compare_previous(original, coverage, scores)
    with pytest.raises(ValueError):
        compare_previous(original, {}, scores)
    scores["a"]["listeners"] = 0.9
    with pytest.raises(ValueError):
        compare_previous(original, coverage, scores)
