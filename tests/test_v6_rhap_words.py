import numpy as np
import pytest

from scripts import v6_rhap_words as rw
from scripts.v6_rhapsodie import Word


def token(a, b, label=False, text="pas"):
    return Word(a, b, text, "L1", (False, False, label), 0)


def test_partial_boundaries_and_chunk_seams():
    ticks = 127
    count = len(list(rw.fe.windows(ticks)))
    h = np.zeros((count, 48, 3))
    for a, (i, j) in zip(h, rw.fe.windows(ticks), strict=True):
        a[: j - i] = np.arange(i, j)[:, None]
        if i:
            a[:16] = 1e9
    timeline = rw.join(h, ticks)
    assert np.array_equal(timeline[:, 0], np.arange(2, ticks))
    y = rw.pool([token(0.04, 0.12), token(0, 0.12)], timeline)
    np.testing.assert_allclose(y[:, 0], [2.5, 7 / 3], atol=1e-6)
    with pytest.raises(ValueError):
        rw.pool([token(0, 15)], timeline)


def test_no_lexical_target_or_future_in_current_features():
    data = [token(0, 0.2), token(0.3, 0.45), token(0.6, 0.88)]
    prior = [token(0, 0.11, True), token(0.11, 0.21)]
    timing, lexical = rw.visible(data, prior)
    x = [token(0, 0.2, True), token(0.3, 0.45, True), token(40, 41, False, "attends")]
    other, words = rw.visible(x, prior)
    np.testing.assert_array_equal(timing[:2], other[:2])
    np.testing.assert_array_equal(lexical[:2], words[:2])


def test_excluding_source_from_training_lexicon():
    a = [token(0, 0.11), token(0.11, 0.29, True)]
    b = [token(0.4, 0.8, True), token(0.8, 0.99, False, "la")]
    stats = rw.crossfit({"a": a, "b": b}, {"c": a})
    np.testing.assert_array_equal(stats["a"][1], rw.visible(a, b)[1])
    np.testing.assert_array_equal(stats["c"][1], rw.visible(a, a + b)[1])
    with pytest.raises(ValueError):
        rw.crossfit({"a": a, "b": b}, {"b": a})
