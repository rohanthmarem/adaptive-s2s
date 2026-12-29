import json
from copy import deepcopy

import numpy as np
import pytest

from scripts import v6_calm_specialist_score as score


def eligible():
    cfg = json.loads(score.PLAN.read_text())
    names = (*score.PREVIOUS, *score.specialist.MODES)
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
        "neutral": {k: {d: {"recall": 0.8} for d in cfg["cohorts"]["listener"]} for k in names},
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


def test_unmasked_neutral_majority_includes_all_three_domain_widths():
    z = np.zeros((3, 4, 5, 8), np.float32)
    z[..., 4] = 1
    z[:, :, 1, 6] = 2
    votes = np.zeros((5, 8))
    votes[:, 4] = [1, 3, 1, 0, 1]
    votes[:, 1] = [0, 2, 1, 0, 2]
    for width in (6, 7, 8):
        assert score.neutral(z, votes[:, :width]) == {"clips": 2, "recall": 0.5, "called_calm": 0.5}
    with pytest.raises(ValueError):
        score.neutral(z, votes * 0)
    with pytest.raises(ValueError):
        score.neutral(z, votes[:-1])


def test_both_inputs_are_matched_and_three_start_axes_preserved():
    z = np.zeros((3, 4, 15, 8), np.float32)
    assert set(dict(score.methods(z, z))) == {*score.PREVIOUS, *score.specialist.MODES}
    for bad in (z[:2], z[:, 0], z[:, :, :-1]):
        with pytest.raises(ValueError):
            list(score.methods(z, bad))
