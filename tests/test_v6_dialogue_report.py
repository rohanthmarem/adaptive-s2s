import numpy as np
import pytest

from scripts.v6_dialogue_report import decisions, summarize


def data():
    return np.array([[4., 0., -1., 32], [1., 4., -2., 33],
                     [-1., 0., 4., 34], [1., 3., 2., 178]], dtype="f")


def test_literal_other_and_off_alphabet_are_distinguished():
    scores, choices, other, off = decisions(list("abcd"), data())
    assert choices == {"a": 1, "b": 0, "c": -1, "d": -1}
    assert scores == {"a": 4., "b": -3., "c": -1., "d": -2.}
    assert other == 1 and off == 1


@pytest.mark.parametrize("col, value", [(3, 33), (3, -10), (0, np.nan), (3, 32.01)])
def test_invalid_outputs_raise(col, value):
    values = data()
    values[0, col] = value
    with pytest.raises(ValueError):
        decisions(list("abcd"), values)


def test_declines_do_not_improve_strict_matched_answers():
    rows = [{"id": k, "act": act, "target": y, "speaker": k, "group": k}
            for k, act, y in zip("abcd", ("check", "acknowledge", "instruct", "align"), (1, 0, None, 1), strict=True)]
    examples = {"primary": [("a", "b"), ("d", "b")]}
    res = summarize(rows, examples, data())
    assert res["strict"]["primary"]["both_right"] == 1
    assert res["strict"]["primary"]["strict_rate"] == .5
    assert res["literal_correct"] == 3
    assert res["all"]["request_recall"] == .5
    assert res["instruction_errors"] == 0
