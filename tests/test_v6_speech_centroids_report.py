from copy import deepcopy

import numpy as np
import pytest
import torch

from scripts import v6_speech_centroids_report as score


def stats():
    arms = {
        k: {
            "unique": {"empty": 0, "at_limit": 0},
            "script": {
                s: {"both": int(k == "wf_gated"), "free": int(k == "wf_gated")} for s in "abc"
            },
        }
        for k in score.worker.NAMES
    }
    effects = {
        k: {"primary": {m: {"delta": 0.05, "interval": [0.001, 0.11]} for m in ("both", "free")}}
        for k in arms
        if k != "wf_gated"
    }
    return arms, effects


@pytest.mark.parametrize(
    "control",
    ["legacy", "permuted", "uniform", "text", "energy_only", "guided_medium232", "mv_wide"],
)
@pytest.mark.parametrize("metric", ["both", "free"])
def test_gate_requires_improvement_in_both_measures(control, metric):
    arms, effects = stats()
    result = score.gate(arms, effects)
    assert result["passed"] and result["larger"]
    assert not result["promote"]
    effects[control]["primary"][metric]["delta"] = 0.04999
    assert score.gate(arms, effects)["passed"] == (control in ("guided_medium232", "mv_wide"))
    assert not score.gate(arms, effects)["larger"]
    effects[control]["primary"][metric] = {"delta": 0.5, "interval": [0, 0.8]}
    assert not score.gate(arms, effects)["larger"]


@pytest.mark.parametrize("quality", ["empty", "at_limit"])
def test_quality(quality):
    arms, effects = stats()
    arms["wf_gated"]["unique"][quality] = 1
    assert not score.gate(arms, effects)["passed"]


def test_single_script_cannot_carry_claim():
    arms, effects = stats()
    arms["legacy"]["script"]["a"]["free"] = 1
    assert score.gate(arms, effects)["passed"]
    arms["legacy"]["script"]["c"]["free"] = 1
    assert not score.gate(arms, effects)["passed"]
    del arms["flattened"]
    with pytest.raises(ValueError):
        score.gate(arms, effects)


def test_pack_shared_rows():
    q = torch.eye(5)[[2, 3, 3, 4, 0, 3]]
    text = torch.tensor([[1], [1], [4], [4], [8], [8]])
    data = {k: q.clone() for k in score.READERS}
    labels = np.array([1, 0, 2, 2, 1, 0], dtype=np.int64)
    choices = score.decisions(text, data, labels)
    for k in score.READERS:
        assert np.array_equal(choices[k], np.array([2, 3, 3, 4, 0, 3]))
    assert choices["permuted"].tolist() == [3, 2, 4, 3, 3, 0]
    assert choices["oracle"].tolist() == labels.tolist()
    labels[:] = 4
    assert choices["oracle"].tolist() != labels.tolist()
    assert torch.equal(q, data["wf_gated"])


def test_select_physical_rows_without_changing_candidate_order():
    z = {
        "generated": np.arange(60).reshape(15, 4),
        "lengths": np.arange(15),
        "logp": np.arange(75).reshape(15, 5),
    }
    base = np.array([5, 10, 0])
    choices = np.array([0, 3, 3])
    rows = score.select(z, base, choices)
    assert rows["lengths"].tolist() == [5, 13, 3]
    assert rows["generated"][:, 0].tolist() == [20, 52, 12]
    assert np.array_equal(rows["logp"], z["logp"][[5, 13, 3]])
    assert z["lengths"].tolist() == list(range(15))


@pytest.mark.parametrize(
    "bad", ["short", "negative", "out", "fractional", "shape", "base", "missing", "extra", "rows"]
)
def test_strict_indices(bad):
    z = {k: np.arange(15) for k in ("generated", "lengths", "logp")}
    base = np.array([5, 10, 0])
    chosen = np.array([0, 3, 3])
    if bad == "short":
        chosen = chosen[:2]
    if bad == "negative":
        chosen[0] = -1
    if bad == "out":
        chosen[0] = 5
    if bad == "fractional":
        chosen = chosen.astype(float)
    if bad == "shape":
        chosen = chosen[:, None]
    if bad == "base":
        base[2] = 1
    if bad == "missing":
        del z["logp"]
    if bad == "extra":
        z["other"] = np.zeros(15)
    if bad == "rows":
        z["generated"] = np.arange(14)
    with pytest.raises(ValueError):
        score.select(z, base, chosen)


@pytest.mark.parametrize(
    "bad", ["target", "order", "label", "reader", "probability", "insufficient", "count"]
)
def test_held_decisions_require_a_matched_panel(bad):
    q = torch.eye(5)[[2, 3, 3, 4, 0, 3]]
    x = torch.tensor([[1], [1], [4], [4], [8], [8]])
    data = {k: q.clone() for k in score.READERS}
    y = np.array([1, 0, 2, 2, 1, 0], dtype=np.int64)
    if bad == "target":
        y[0] = 5
    if bad == "order":
        y = y[None]
    if bad == "label":
        y = y.astype(float)
    if bad == "reader":
        del data["wf_raw"]
    if bad == "probability":
        data["mv_wide"][0] = 0
    if bad == "insufficient":
        x[1, 0] = 5
    if bad == "count":
        data["wf_gated"] = q[:5]
    with pytest.raises(ValueError):
        score.decisions(x, data, y)


def test_controller_shape():
    plan = score.job.PLAN
    outputs = score.worker.output_names(plan)
    record = {
        "targets": list(range(96)),
        "unchanged": {"speech": "a" * 64, "decoder": "b" * 64},
        "layout": (["linear_attention"] * 3 + ["full_attention"]) * 6,
        "arms": {
            k: {"seconds": 1, "peak_bytes": 200, "rows": score.worker.rows(k)} for k in outputs
        },
        "seconds": 60,
        "original": {"identical": 110, "error": 0},
    }
    score.audit(record)
    for key in outputs:
        bad = deepcopy(record)
        bad["arms"][key]["rows"] -= 1
        with pytest.raises(ValueError):
            score.audit(bad)
