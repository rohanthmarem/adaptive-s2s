import json
from copy import deepcopy

import pytest

from scripts import v6_calm_history_score as score


def eligible():
    cfg = json.loads(score.PLAN.read_text())
    names = score.history.ARMS
    effects = {
        k: {
            "open": {"delta": 0.05, "exact_p": 0.03125, "seed": [0.03, 0.04, 0.08]},
            "accuracy": {"delta": -0.02},
        }
        for k in names
        if k != score.PRIMARY
    }
    transfer = {
        "contrasts": effects,
        "eight": {
            k: {"accuracy": [0.0, 0.0, 0.0, 0.25 if k == score.PRIMARY else 0.05]} for k in names
        },
    }
    listener = {
        "contrasts": {k: {"equal_domain": {"listener_ce": {"ci": [-0.01, 0.01]}}} for k in effects},
        "neutral": {
            k: {d: {"recall": 0.6 if k == "family" else 0.8} for d in cfg["cohorts"]["listener"]}
            for k in names
        },
    }
    return cfg, transfer, listener


def test_prescribed_gate_and_no_posthoc_substitution():
    cfg, morgan, listener = eligible()
    assert score.gate(cfg, morgan, listener)["passed"]
    for key, bad in (
        ("seed", [0.07, 0.01, 0.0]),
        ("seed", [0.04, 0.05]),
        ("exact_p", 0.0625),
        ("delta", 0.0499),
    ):
        changed = deepcopy(morgan)
        changed["contrasts"][score.GENERAL]["open"][key] = bad
        assert not score.gate(cfg, changed, listener)["passed"]
    for name in (score.AUX, "reverse", "constant"):
        changed = deepcopy(morgan)
        changed["contrasts"][name]["open"]["delta"] = -0.01
        assert not score.gate(cfg, changed, listener)["passed"]
    morgan["contrasts"].pop("balanced")
    with pytest.raises(ValueError):
        score.gate(cfg, morgan, listener)


def test_transfer_rejects_lost_signals_or_harmed_majority_neutral():
    cfg, morgan, listener = eligible()
    changed = deepcopy(morgan)
    changed["contrasts"][score.GENERAL]["accuracy"]["delta"] = -0.021
    assert not score.gate(cfg, changed, listener)["passed"]
    reduced = deepcopy(morgan)
    reduced["eight"][score.PRIMARY]["accuracy"][3] = 0.249
    assert not score.gate(cfg, reduced, listener)["passed"]
    lost = deepcopy(listener)
    lost["neutral"][score.PRIMARY]["cremad"]["recall"] = 0.5
    assert not score.gate(cfg, morgan, lost)["passed"]
    listener["contrasts"][score.GENERAL]["equal_domain"]["listener_ce"]["ci"][1] = 0.011
    assert not score.gate(cfg, morgan, listener)["passed"]


def test_turn_history_claim_is_separate_and_stricter():
    cfg, transfer, listening = eligible()
    assert score.gate(cfg, transfer, listening)["history"]
    for key, value in (("delta", 0), ("exact_p", 0.0625)):
        current = deepcopy(transfer)
        current["contrasts"]["foreign"]["open"][key] = value
        result = score.gate(cfg, current, listening)
        assert result["passed"] and not result["history"]
    for row in listening["neutral"]["family"].values():
        row["recall"] = 0.8
    result = score.gate(cfg, transfer, listening)
    assert not result["passed"] and not result["history"]


def test_incomplete_neutral_audit_is_refused():
    cfg, transfer, listening = eligible()
    del listening["neutral"]["family"]["italian"]
    with pytest.raises(ValueError):
        score.gate(cfg, transfer, listening)
