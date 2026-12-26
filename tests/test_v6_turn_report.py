import numpy as np
import pytest

from scripts.v6_turn_report import assess, decisions, filtered


def test_separates_reply_from_confirmation_and_leaves_out_of_scope_unanswered():
    data = np.array([[.01, -2, -1, 0], [0, .3, 1, 1], [-2, .4, 2, -1]])
    names = ["a", "b", "c"]
    probability, choice, reply, actions = decisions(names, data)
    assert (choice["b"], reply["b"], actions["b"]) == (.3, 1., 1)
    assert filtered(probability, {"a": 1, "b": 1, "c": 0}, .5) == {"a": 1, "b": -1, "c": -1}
    for broken in (data[:2], data[:, :3], data * np.nan, data + .01):
        with pytest.raises(ValueError):
            decisions(names, broken)
    with pytest.raises(ValueError):
        filtered(probability, {"a": 0}, .5)


def test_fail_when_instruction_errors_exceed_bound():
    data = {"request_precision": .71, "request_recall": .46, "instruction_to_request": .1,
            "other_to_request": .09, "other_to_ack": .12}
    assert assess(data)
    assert not assess({**data, "instruction_to_request": .101})
    assert not assess({**data, "request_precision": None})
    assert not assess({**data, "request_recall": .44})
