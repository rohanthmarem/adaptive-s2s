from dataclasses import replace

import numpy as np
import pytest

from scripts import v6_update_transfer as run
from scripts.v6_fresh_requests import Key
from scripts.v6_update_choice import Decision


def decision():
    return Decision(1, np.array([-1.0, 2.0]), 0, 1, np.array([-0.5, 1.0]))


def test_gate_change_and_nonpositive_counts_come_from_margins():
    x = run.trace(decision())
    assert x.tolist() == [0, 1, 1, 0, 0]
    assert run.trace(
        replace(decision(), index=0, update_index=None, scores=np.array([-1.0, -0.5]))
    ).tolist() == [0, -1, 0, 1, 0]
    assert run.trace(
        replace(decision(), index=0, update_index=None, scores=np.ones(2))
    ).tolist() == [0, -1, 0, 0, 1]


@pytest.mark.parametrize(
    "change",
    [
        {"index": -1},
        {"index": 0},
        {"update_index": None},
        {"base_index": 2},
        {"scores": np.array([0.5, np.nan])},
        {"scores": np.array([1.0, 1.0])},
        {"logits": np.array([0.0, np.inf])},
        {"logits": np.zeros(3)},
    ],
)
def test_impossible_gate_trace_rejected(change):
    with pytest.raises(ValueError):
        run.trace(replace(decision(), **change))


def test_shared_update_is_counted_once_per_two_queries():
    a = Key(0, 0, 0, 1, 1, -1, 1)
    b = replace(a, topic=1)
    c = replace(a, previous_neutral=None)
    d = replace(c, topic=1)
    yes = run.trace(decision())
    no = run.trace(Decision(None, np.zeros(2), None, None, np.array([-1.0])))
    traces = np.stack([yes, no, yes, no])
    result = run.diagnostics([b, c, a, d], traces)
    assert result["exception"]["paired"]["same_update"] == 1
    assert result["core"]["paired"]["same_update"] == 0
    assert result["exception"]["licensed"]["changed"] == 1
    assert result["exception"]["override"]["fired"] == 1
    assert result["core"]["fixed"]["nonpositive"] == 1
    for keys in [[a, b, a, b], [c, b], [a, b, c]]:
        with pytest.raises(ValueError):
            run.diagnostics(keys, traces[: len(keys)])


def test_exchange_matches_last_axis_only():
    select = np.array([1, 0])
    edges = np.array([[-0.5, 1.5], [2.0, 0.0]])
    p = np.linspace(0, 1, 192, dtype=np.float32).reshape(24, 2, 2, 2)
    data = {"matched": p}
    given = {"matched": run.prior.decide(edges, select, p)}
    out = run.interventions(edges, select, data, given)
    assert set(data) == set(given) == {"matched"}
    assert np.array_equal(out["exchanged"], given["matched"][..., ::-1])
    assert np.array_equal(out["oracle"], np.broadcast_to(edges, (24, 2, 2, 2)))
    with pytest.raises(ValueError):
        run.interventions(edges, select, data, {"matched": -given["matched"]})


def test_key_stays_sealed_after_replay_mismatch(monkeypatch):
    monkeypatch.setattr(run, "committed", lambda path: {"sha": "before"})
    monkeypatch.setattr(run, "predict", lambda: ({"sha": "after"}, None))
    monkeypatch.setattr(run.panel, "key", lambda: pytest.fail("joined labels"))
    with pytest.raises(ValueError, match="replay"):
        run.score()


def test_actor_resampling_requires_positive_lower_bound_without_rounding():
    group = {
        "metrics": {k: {"rate": 0.875} for k in ("fixed", "override")},
        "strict4_takes": [{"hits": 1}, {"hits": 1}],
    }
    positive = {
        k: {"interval": [0.01, 0.02]}
        for k in ("joint8", "core_joint8", "licensed", "fixed", "override")
    }
    comparisons = {
        k: dict(positive)
        for k in ("P58", "P61", "shuffled", "exchanged", "small", "wide")
    }
    checks, scale = run.checks(group, comparisons)
    assert all(checks.values()) and scale
    comparisons["P61"]["override"] = {"interval": [0.0, 0.04]}
    comparisons["small"]["joint8"] = {"interval": [0.0, 0.01]}
    checks, scale = run.checks(group, comparisons)
    assert not all(checks.values()) and not scale
