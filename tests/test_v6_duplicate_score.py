import copy

import pytest

from scripts import v6_delivery_metrics as m
from scripts import v6_duplicate_score as fix

STOP = [16]


def capture(gap=1.204641241758786e-6):
    rows = [
        {
            "soft": {"scores": [-0.4, -0.4 - gap], "tokens": [1, 16]},
            "flat": {"failure": "interrupted"},
        },
        {
            "soft": {"scores": [-0.6, -0.6000001], "tokens": [1, 16]},
            "flat": {"failure": "interrupted"},
        },
        {"soft": {"scores": [-0.2, -0.20011], "tokens": [1, 16]}},
        {"soft": {"scores": [-0.3, -0.1], "tokens": [2, 16]}},
    ]
    schedule = [
        {"soft": "x", "flat": "missing"},
        {"soft": "y", "flat": "missing"},
        {"soft": "a"},
        {"soft": "b"},
    ]
    jobs = {
        k: {"answers": [[1, 16], [1, 16] if k in ("x", "y", "missing") else [2, 16]]}
        for k in ("x", "y", "a", "b", "missing")
    }
    panel = [
        [{"teacher_response": "same"}] * 2,
        [{"teacher_response": "a"}, {"teacher_response": "b"}],
    ]
    return rows, schedule, jobs, panel


def test_original_duplicate_guard_still_rejects_the_archived_gap():
    rows, *_ = capture()
    with pytest.raises(ValueError, match="duplicate"):
        m.score_row(rows[0]["soft"], 0, ["same"] * 2, STOP, str, set(), set(), 1e-6)


def test_archived_duplicate_is_a_loss_for_strict_preference_with_either_slot():
    inputs = capture()
    saved = copy.deepcopy(inputs)
    choices, audit = fix.views(*inputs, STOP)
    assert audit["physical"] == 5 and audit["duplicates"] == 2
    assert audit["interrupted"] == 1 and audit["duplicate_above_margin"] == 1
    for index, view in enumerate(choices):
        assert view[2:] == saved[0][2:]
        assert view[0]["flat"] == saved[0][0]["flat"]
        assert view[0]["soft"]["scores"] == [saved[0][0]["soft"]["scores"][index]] * 2
        pair = [r["soft"] for r in view[:2]]
        graded = m.grade(pair, ["same", "same"], pair, STOP, str, set(), set())
        assert graded["ties"] == 2 and not any(graded[k] for k in m.BINARY)
        pair = [r["soft"] for r in view[2:]]
        assert m.grade(pair, ["a", "b"], pair, STOP, str, set(), set())["both"] == 1
    assert inputs == saved


@pytest.mark.parametrize(
    "defect", ["large", "invalid", "close", "text", "tokens", "orphan", "missing", "alias"]
)
def test_no_repair_if_inputs_do_not_explain_the_discrepancy(defect):
    rows, schedule, jobs, panel = capture()
    if defect == "large":
        rows[0]["soft"]["scores"][1] = -0.43
    elif defect == "invalid":
        rows[0]["soft"]["scores"][1] = float("nan")
    elif defect == "close":
        rows[2]["soft"]["scores"][1] = -0.200001
    elif defect == "text":
        panel[0][1] = {"teacher_response": "different"}
    elif defect == "tokens":
        jobs["x"]["answers"][0] = [3, 16]
    elif defect == "orphan":
        jobs["extra"] = jobs["a"]
    elif defect == "missing":
        del schedule[1]["soft"]
    else:
        rows[1]["flat"] = rows[1]["soft"]
    with pytest.raises(ValueError):
        fix.views(rows, schedule, jobs, panel, STOP)
