import sys

import numpy as np
import pytest

from scripts import v6_act_transfer as task
from scripts import v6_act_transfer_score as grade
from scripts import v6_conditioned_act as reader


def selected():
    return np.array([[True, False, True, True], [False, True, False, False]])


def test_text_actions_remain_anonymous_and_batch_independent():
    rng = np.random.default_rng(23)
    p = rng.dirichlet(np.ones(3), size=8)
    p[3] = 0
    p[1] = [0.5, 0.5, 0]
    conditional = rng.dirichlet(np.ones(4), size=(13, 3))
    q = np.arange(13)[::-1]
    result = task.routes(conditional, p, p, q, 3)
    assert np.array_equal(result["hard_route"], reader.route(conditional, p, hard=True))
    assert np.array_equal(result["marginal"], reader.route(conditional, p))
    assert np.array_equal(result["opposite_query"], reader.route(conditional[q], p))
    assert (result["hard_route"][1] == -1).all()
    assert (result["no_audio"][3] == -2).all()
    assert np.array_equal(result["no_audio"][1], result["no_audio"][4])
    with pytest.raises(ValueError):
        task.routes(conditional, p, p[:6], q, 4)


def test_each_fault_is_charged_once_and_all_styles_stay_together():
    hits = np.ones((2, 4, 3, 4, 2, 2, 2, 3), bool)
    hits[0, 0, 1, 0, 0, 0, 0, 0] = False
    hits[0, 0, 0, 0, 0, 1, 0, 0] = False
    hits[0, 0, 0, 1, 0, 1, 0, 1] = False
    hits[1, 1, 2, 3, 0, 0, 0, 0] = False
    hits[1, 2] = False
    hits[1, 1, 2, 3, 0, 0, 0, 2] = False
    result, strict = grade.matched(hits, selected())
    assert result["strict4"]["correct"] == 63
    assert result["strict4"]["mean"] == pytest.approx((47 / 48 + 1) / 2)
    assert result["inverse_strict4"]["correct"] == 63
    assert result["both_polarities_strict8"]["correct"] == 62
    assert result["strict6"]["correct"] == 62
    assert result["joint_styles"]["correct"] == 15
    assert result["override_all_three"]["correct"] == 127
    assert result["override_accuracy"]["correct"] == 383
    assert result["style"][0]["n"] == 16
    assert result["layout"][0]["correct"] == 31
    assert strict.shape == (2, 4, 4, 2, 2)
    assert np.array_equal(grade.recount_matched(hits), strict)


@pytest.mark.parametrize("phrase", range(4))
def test_target_status_axis_depends_on_queried_phrase(phrase):
    hits = np.ones((2, 4, 3, 4, 4, 4, 2, 3), bool)
    hits[0, phrase, 1, 2, 1, 3, 0, 0] = False
    hits[0, phrase, 1, 2, 2, 3, 0, 1] = False
    include = np.ones((2, 4), bool)
    result, strict = grade.truth(hits, include)
    assert result["joint"]["correct"] == 256 - (1 if phrase % 2 == 0 else 2)
    assert result["direct"]["correct"] == result["inverse"]["correct"] == 255
    assert result["equal_status"]["correct"] == result["equal_status"]["n"]
    assert result["per_target_status"][3]["correct"] == 512 - 2 * (phrase % 2)
    assert np.array_equal(grade.recount_truth(hits), strict)


def test_always_blocked_fails_joint_even_when_marginal_is_high():
    hits = np.ones((2, 4, 3, 4, 4, 4, 2, 3), bool)
    hits[:, ::2, 1, :, 3, :, :, :2] = False
    hits[:, 1::2, 1, :, :, 3, :, :2] = False
    r, j = grade.truth(hits, selected())
    assert not j.any()
    assert r["questions"]["mean"] == 0.75
    assert r["both_cleared"]["mean"] == 0.0
    assert r["both_blocked"]["mean"] == 1.0


def test_bootstrap_weights_actors_before_pooled_groups():
    a = np.ones((2, 4, 4, 2, 2), bool)
    b = a.copy()
    a[1, 1] = False
    b[0, 0] = False
    result = grade.paired({"marginal": a, "hard_route": b}, selected())["marginal"][
        "hard_route"
    ]
    assert result["gain"] == pytest.approx(-1 / 3)
    assert result["wins"] == result["losses"] == 16
    assert result["interval"] == pytest.approx([-1, 1 / 3])


def test_gates_veto_shortcuts_and_hidden_regressions():
    minimum = {
        "absolute_macro": 0.6,
        "worst_style": 0.45,
        "retention_delta": -0.1,
        "question_truth_table_both_polarities": 0.5,
        "positive_lower_bound_vs": ["none"],
    }
    info = {
        "strict4": {"mean": 0.69},
        "style": [{"mean": 0.65}] * 4,
        "truth": {"joint": {"mean": 0.71}},
    }
    effects = {"P60.marginal": {"gain": -0.04}, "none": {"interval": [0.1, 0.6]}}
    assert grade.gates(info, effects, minimum)["pass"]
    info["style"][3] = {"mean": 0.44}
    assert not grade.gates(info, effects, minimum)["pass"]
    info["style"][3] = {"mean": 0.7}
    effects["none"]["interval"][0] = 0.0
    assert not grade.gates(info, effects, minimum)["pass"]


def test_deny_unseparated_key(monkeypatch):
    monkeypatch.setitem(sys.modules, "scripts.v6_act_transfer_panel_key", object())
    with pytest.raises(ValueError, match="fresh process"):
        task.predict(None, None, {})


def test_blind_grid_rejoins_actor_phrase_and_act_by_id(monkeypatch):
    from types import SimpleNamespace

    from scripts import v6_act_transfer_panel_key as key
    from scripts import v6_reasoning_acts_text as official

    pairs = (("Yellow train", "Blue plane"), ("Green balloon", "Black chair"))
    monkeypatch.setattr(official, "PAIRS", (*official.PAIRS[:3], *pairs))
    hashes = task.surface.prompt_hashes()
    grid = key.panel(hashes)
    n = 24
    ids = np.arange(n * 32, dtype=np.uint16).reshape(n, 32).astype(np.uint8)
    ids[:, 0] = np.arange(n)
    order = np.random.default_rng(11).permutation(n).reshape(-1, 4, 3)
    phrase, acts = np.empty((2, n), np.int64)
    phrase[order] = np.arange(7, 11)[:, None]
    acts[order] = np.arange(3)
    decisions = np.empty((1536, 3), np.int8)
    decisions[grid.all_rows] = grid.all_targets
    probs = np.eye(4)[decisions]
    predictions = {
        "id": ids,
        "conditional": probs,
        "marginal": decisions[:, acts].T.copy(),
    }
    data = SimpleNamespace(
        phrase=phrase,
        order=order,
        acts=acts,
        bank={"id": ids},
        valid=np.ones(n, bool),
        donors=lambda: np.arange(n),
    )
    joined = grade.aligned(predictions, data, grid, ["marginal"])
    expected = grid.all_targets.transpose(1, 6, 0, 2, 3, 4, 5)
    actual = joined["marginal"][order].reshape(len(order), *expected.shape)
    assert (actual == expected).all()
    assert np.array_equal(joined["marginal"], joined["true_act"])
    assert not np.array_equal(joined["marginal"], joined["swap_S_Q"])
    matched_index = (np.argsort(grid.all_rows.ravel())[grid.rows] % 96).transpose(
        1, 0, 2
    )[None, :, None]
    matched = np.take_along_axis(actual.reshape(2, 4, 3, 4, 96), matched_index, axis=4)
    assert (matched == grid.targets.transpose(1, 3, 0, 2)).all()
    predictions["id"] = ids[::-1]
    with pytest.raises(ValueError, match="alignment"):
        grade.aligned(predictions, data, grid, ["marginal"])
