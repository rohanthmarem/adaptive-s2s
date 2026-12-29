from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from scripts import v6_mandarin_readout as run


def timelines():
    return run.schedule(
        [str(a) + "1" + format(i, "03") for a in range(1, 7) for i in range(1, 10)], False
    )


def test_schedule_never_enrolls_current_turn_or_another_speaker():
    p = timelines()
    assert p["rounds"].shape == (8, 54)
    for t, own in enumerate(p["self"]):
        for i, row in enumerate(own):
            valid = row[row >= 0]
            assert len(valid) == min(p["rounds"][t, i], 8)
            assert (p["actors"][valid] == p["actors"][i]).all()
            assert (p["rounds"][t, valid] < p["rounds"][t, i]).all()
            foreign = p["foreign"][t, i]
            assert (p["actors"][foreign[foreign >= 0]] != p["actors"][i]).all()


def test_label_and_text_permutations_do_not_enter_schedule():
    rows = [str(a) + "6" + format(200 - i, "03") for a in range(1, 7) for i in range(1, 10)]
    other = run.schedule(rows, False)
    for k, x in timelines().items():
        np.testing.assert_array_equal(x, other[k])


@pytest.mark.parametrize("fault", ["few", "actors", "shape", "dup"])
def test_schedule_rejects_missing_people_and_replays(fault):
    rows = [str(a) + "2" + format(i, "03") for a in range(1, 7) for i in range(1, 10)]
    if fault == "few":
        rows = rows[:6]
    if fault == "actors":
        rows = rows[:-9]
    if fault == "shape":
        rows[0] = "05123"
    if fault == "dup":
        rows[-1] = rows[0]
    with pytest.raises(ValueError):
        run.schedule(rows, False)
    with pytest.raises(ValueError):
        run.schedule(rows)


class Head(nn.Module):
    def forward(self, x, y):
        return x - y, torch.zeros_like(x)


def make():
    p = timelines()
    x = np.random.default_rng(728).normal(size=(54, 8)).astype(np.float32)
    heads = [(Head().eval(), a) for a in (0.25, 1.0, 2.0)]
    return p, x, heads


def test_frozen_reader_splits_and_clocks():
    p, x, h = make()
    scores = run.trials(x, p, h)
    assert scores.shape == (3, 4, 8, 54, 8)
    np.testing.assert_array_equal(scores[2, 2, 0], 2 * x)
    np.testing.assert_array_equal(scores[0, 2, 0], 0.25 * x)
    assert (scores[:, 0] != scores[:, 1]).any()
    assert (scores[:, 2] != scores[:, 3]).any()


@pytest.mark.parametrize(
    "fault", ["unscaled", "missing", "extra", "data", "dtype", "train", "seeds", "bad_alpha"]
)
def test_wrong_listener_fails(fault):
    p, x, h = make()
    if fault == "unscaled":
        h[0] = (h[0][0], 0)
    elif fault == "missing":
        h.pop()
    elif fault == "extra":
        h.append(h[0])
    elif fault == "data":
        x[0, 1] = np.nan
    elif fault == "dtype":
        x = x.astype(float)
    elif fault == "train":
        h[0][0].train()
    elif fault == "seeds":
        x = x[:-1]
    elif fault == "bad_alpha":
        h[1] = (h[1][0], np.inf)
    with pytest.raises(ValueError):
        run.trials(x, p, h)


@pytest.mark.parametrize(
    "fault", ["cold", "other", "static", "future", "axis", "dtype", "nan", "unknown"]
)
def test_bad_history_or_precision_not_recorded(fault):
    p, x, h = make()
    s = run.trials(x, p, h)
    first = np.flatnonzero(p["rounds"][0] == 0)[0]
    if fault == "cold":
        s[0, 0, 0, first, 0] += 2
    if fault == "other":
        s[0, 1, 0, first, 0] += 2
    if fault == "static":
        s[0, 2, 1, 2, 0] += 2
    if fault == "future":
        s[0, 3, 1, 1, 0] += 2
    if fault == "axis":
        s = s[:, 1:]
    if fault == "dtype":
        s = s.astype(np.float64)
    if fault == "nan":
        s[2, 0, 1, 0, 0] = np.nan
    if fault == "unknown":
        s = s[..., :7]
    with pytest.raises(ValueError):
        run.audit(s, p)


def test_no_replacement_of_stored_predictions(tmp_path):
    p, x, h = make()
    scores = run.trials(x, p, h)
    dest = tmp_path / "f.npz"
    meta = {"case": "seeded"}
    stamp = run.record(dest, meta, scores, p, True)
    assert len(stamp) == 64
    np.testing.assert_array_equal(run.load(dest, meta, p, stamp), scores)
    assert run.record(dest, meta, scores, p, False) == stamp
    with pytest.raises(ValueError):
        run.record(dest, meta, scores, p, True)
    with pytest.raises(ValueError):
        run.record(dest, meta, scores + 0.001, p, False)
    with pytest.raises(ValueError):
        run.load(dest, meta, p, "a" * 64)
    with pytest.raises(ValueError):
        run.load(dest, {"case": "other"}, p, stamp)


def test_matrix_layout():
    spec = run.study.SPEC["predictions"]
    assert {k: list(run.readout.layout(k)) for k in run.readout.ARMS} == spec["layout"]
    assert tuple(spec["controls"]) == run.CONTROLS
    assert all(len(view) == 5 for view in spec["layout"].values())
    assert run.ROOT.is_relative_to(Path("out"))
