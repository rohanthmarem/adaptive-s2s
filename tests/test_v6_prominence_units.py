import numpy as np
import pytest

from scripts import v6_prominence_units as audit


def test_nonlexical_intervals_include_untrimmed_edges_and_exclude_rounding():
    words = [["a", 0.03, 0.12], ["b", 0.120012, 0.3], ["a", 0.34, 0.42], ["c", 0.42, 0.47]]
    got = audit.gaps(words, 0.6)
    np.testing.assert_allclose(got[0], [0.03, 0.13])
    np.testing.assert_allclose(got[1], [0.04])
    for data, total in [
        ([], 1.0),
        (words, 0.20),
        ([["a", 0.4, 0.1]], 1.0),
        ([["a", 0.0, 0.2], ["b", 0.19, 0.32]], 1.0),
        (words, np.nan),
    ]:
        with pytest.raises(ValueError):
            audit.gaps(data, total)


def test_all_answers_count_twice_when_a_worker_repeats():
    one = {"stem": "x", "score": [0, 1]}
    other = {"stem": "x", "score": [1, 0]}
    rows = {"a": {"annotations": [one, one]}, "b": {"annotations": [other]}}
    scores = audit.responses(rows)
    assert scores["x"][0] == 3
    np.testing.assert_allclose(scores["x"][1], [1 / 3, 2 / 3])
    with pytest.raises(ValueError):
        audit.responses({"a": {"annotations": [one, {"stem": "x", "score": [0]}]}})


def test_no_real_words_or_model_outputs_change_when_extra_intervals_are_counted():
    p = np.array([0.6, 0.34, 0.8, 0.23])
    y = np.array([0.5, 0.6, 1.0, 0.0])
    primary = audit.metrics(y, p)
    extra = audit.metrics(y, p, 2, 0.0)
    assert extra["bce"] == pytest.approx(primary["bce"] * 4 / 6)
    assert extra["pearson"] == pytest.approx(np.corrcoef(np.r_[p, 0, 0], np.r_[y, 0, 0])[0, 1])
    assert audit.metrics(y, p, 2, 0.2)["bce"] == pytest.approx(extra["bce"] - 2 * np.log(0.8) / 6)
    assert primary["count"] == 4 and extra["count"] == 6
    assert np.array_equal(p, [0.6, 0.34, 0.8, 0.23])
    for target, score, n, q in [
        (y, p[:2], 1, 0),
        (y, np.full(4, np.nan), 0, 0),
        (y, p, -1, 0),
        (y, p, 3, 1.4),
    ]:
        with pytest.raises(ValueError):
            audit.metrics(target, score, n, q)
