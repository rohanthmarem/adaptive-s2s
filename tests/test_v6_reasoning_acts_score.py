from copy import deepcopy

import numpy as np
import pytest

from scripts import v6_reasoning_acts_inputs as inputs
from scripts import v6_reasoning_acts_panel as panel
from scripts import v6_reasoning_acts_replay as replay
from scripts import v6_reasoning_acts_score as score


@pytest.fixture
def sample(monkeypatch):
    plan = panel.protocol()
    plan["split"]["held"].update(start=210, stop=213, rows=36, triplets=12)
    plan["evaluation"]["draws"] = 257
    for mod in (score, replay, inputs):
        monkeypatch.setattr(mod, "protocol", lambda: plan)
    rng = np.random.default_rng(42)
    n = 36
    acts = np.tile(np.arange(3, dtype=np.uint8), 12)
    raw = {
        "actor": np.repeat(np.arange(210, 213, dtype=np.int32), 12),
        "phrase": np.tile(np.repeat(np.arange(7, 11, dtype=np.uint8), 3), 3),
        "id": rng.integers(0, 256, (n, 32), np.uint8),
        "valid": np.arange(n) >= 3,
        "views": rng.normal(size=(n, 3, 5, 192)).astype(np.float32),
        "logits": np.zeros((n, 3, 3, 8), np.float32),
        "prosody": np.zeros((n, 20), np.float32),
    }
    raw["views"][:3] = 0
    labels = {"id": raw["id"][::-1], "act": acts[::-1]}
    perm = rng.permutation(n)
    data = inputs.Recordings("held", {k: v[perm] for k, v in raw.items()})
    key = {
        **labels, "bank_id": data.bank["id"], "actor": data.actor, "phrase": data.phrase,
        "valid": data.valid, "native": data.actor != 211,
    }
    truth = panel.panel().targets[data.phrase[:, None] - 1, np.arange(24), acts[perm, None]]
    base = np.eye(4, dtype=np.float32)[truth]
    perfect = np.stack([base] * 3)
    constant = np.zeros_like(perfect)
    constant[..., 2] = 1
    guesses = np.eye(3, dtype=np.float32)[acts[perm]]
    guesses[~data.valid] = 0
    blind = {k: constant.copy() for k in plan["adapter"]["fits"]}
    blind.update(
        id=data.bank["id"], full=guesses, light=guesses.sum(1, keepdims=True) * np.full((n, 3), 1 / 3, np.float32),
        native_text=constant[0], continuous=perfect, cyclic_audio=perfect[:, data.donors()],
        opposite_gloss=perfect[..., [1, 0, 2, 3]], reversed_deltas=perfect.copy(),
    )
    return data, blind, key, data.join(labels)


def test_strict_denominator_and_replay(sample):
    data, blind, key, acts = sample
    report = score.score(data, blind, acts, key["native"])
    for name, groups, actors in (("full", 48, 3), ("complete", 44, 3), ("native_complete", 28, 2)):
        result = report[name]
        assert result["groups"] == groups and result["actors"] == actors
        metrics = result["metrics"]
        assert metrics["continuous"]["strict4"]["correct"] == min(44, groups)
        assert metrics["parsed_full"]["strict4"] == metrics["continuous"]["strict4"]
        assert metrics["parsed_light"]["strict4"]["correct"] == 0
        assert metrics["parsed_light"]["override_accuracy"] == metrics["continuous"]["override_accuracy"]
        assert metrics["hard"]["strict4"]["correct"] == 0
        assert metrics["question_statement_exchange"]["strict4"]["correct"] == 0
        assert metrics["cyclic_audio"]["strict4"]["correct"] == 0
        assert metrics["opposite_gloss"]["strict4"]["correct"] == 0
        assert result["paired"]["parsed_full"]["interval"] == [0, 0]
        assert result["acts"]["full"]["accuracy"] == 1
        assert result["acts"]["full"]["brier"] == 0
        assert result["acts"]["light"]["accuracy"] == 0
    assert report["full"]["metrics"]["continuous"]["missing"] == 72
    assert report["full"]["metrics"]["continuous"]["strict4"]["mean"] == pytest.approx(11 / 12)
    assert report["complete"]["metrics"]["continuous"]["both_polarities_strict8"]["mean"] == 1
    assert not report["evidence"]["added_value"] and not report["evidence"]["promotion"]
    assert replay.reconcile(blind, key, report)["verified"]


def test_actor_means_and_differing_act_requirements(sample):
    data, blind, key, acts = sample
    reduced = (data.actor == 210) & (acts == 1)
    blind["continuous"][:, reduced, :, :] = 0
    blind["continuous"][:, acts == 2, ::3, :] = 0
    blind["cyclic_audio"] = blind["continuous"][:, data.donors()]
    result = score.score(data, blind, acts, key["native"])
    direct = result["complete"]["metrics"]["continuous"]
    assert direct["strict6"]["mean"] == 0
    assert direct["strict4"]["mean"] == pytest.approx(2 / 3)
    assert direct["strict4"]["correct"] / direct["strict4"]["n"] == pytest.approx(8 / 11)
    assert direct["ties"] == 3 * 24 + 11 * 8
    assert replay.reconcile(blind, key, result)["verified"]


def test_exact_donor_and_key_rejections(sample):
    data, blind, key, acts = sample
    with pytest.raises(ValueError):
        score.score(data, {**blind, "id": blind["id"][::-1]}, acts, key["native"])
    with pytest.raises(ValueError):
        score.score(data, {**blind, "cyclic_audio": blind["continuous"]}, acts, key["native"])
    with pytest.raises(ValueError):
        score.score(data, {**blind, "extra": blind["continuous"]}, acts, key["native"])
    with pytest.raises(ValueError):
        score.score(data, blind, acts * 0, key["native"])


def test_replay_detects_changed_metric_interval_and_key(sample):
    data, blind, key, acts = sample
    report = score.score(data, blind, acts, key["native"])
    drift = deepcopy(report)
    drift["full"]["metrics"]["continuous"]["strict4"]["correct"] -= 1
    with pytest.raises(ValueError):
        replay.reconcile(blind, key, drift)
    drift = deepcopy(report)
    drift["complete"]["paired"]["parsed_full"]["interval"][1] = 0.01
    with pytest.raises(ValueError):
        replay.reconcile(blind, key, drift)
    with pytest.raises(ValueError):
        replay.reconcile(blind, {**key, "act": np.roll(key["act"], 1)}, report)


def test_empty_sensitivity_is_reported(sample):
    data, blind, key, acts = sample
    key["native"] = np.zeros(data.count, bool)
    report = score.score(data, blind, acts, key["native"])
    assert report["native_complete"] == {"actors": 0, "triplets": 0, "groups": 0, "actions": 0}
    assert replay.reconcile(blind, key, report)["verified"]
