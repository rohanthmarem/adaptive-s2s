import numpy as np
import pytest

from scripts import v6_residual_score as s


def wins():
    return {
        k: {
            d: {
                "listener_ce": {
                    "delta": -0.005,
                    "ci": [-0.012, -0.001],
                    "valid": 10000,
                },
                "majority_accuracy": {
                    "delta": 0.0,
                    "ci": [-0.01, 0.01],
                    "valid": 10000,
                },
            }
            for d in (*s.DOMAINS, "equal_domain")
        }
        for k in s.comparators()
    }


def test_separate_exploratory_control_cannot_change_gate():
    pairs = wins()
    pairs["full.self"]["equal_domain"]["listener_ce"]["ci"][1] = 0.004
    assert s.gates(pairs)["passed"] is True
    pairs["late.self"]["cremad"]["listener_ce"].update(delta=0, ci=[-0.01, 0.01])
    assert s.gates(pairs)["wins"] == 2
    assert s.gates(pairs)["passed"] is True
    pairs["late.self"]["ravdess"]["listener_ce"].update(delta=0, ci=[-0.01, 0.01])
    assert s.gates(pairs)["passed"] is False


@pytest.mark.parametrize(
    "label",
    [
        "late.self",
        "gated.self",
        "discarded.empty",
        "discarded.foreign",
        "retained.self",
        "rotate",
        "zero",
    ],
)
def test_uncertain_control_is_a_failure(label):
    rows = wins()
    rows[label]["equal_domain"]["listener_ce"]["ci"][1] = 0
    assert not s.gates(rows)["passed"]


def test_material_change_and_majority_accuracy_both_required():
    panels = wins()
    panels["late.self"]["equal_domain"]["majority_accuracy"]["delta"] = -1e-9
    assert not s.gates(panels)["passed"]
    panels = wins()
    panels["late.self"]["equal_domain"]["listener_ce"]["delta"] = -0.00499
    assert not s.gates(panels)["passed"]


def test_missing_domain_or_nonfinite_interval_never_passes():
    panel = wins()
    del panel["rotate"]["italian"]
    with pytest.raises(ValueError):
        s.gates(panel)
    panel = wins()
    panel["late.self"]["cremad"]["listener_ce"]["ci"][0] = np.nan
    with pytest.raises(ValueError):
        s.gates(panel)
    with pytest.raises(ValueError):
        s.gates({"late.self": wins()["late.self"]})


def test_changed_prior_stress_fails_even_if_means_match():
    sample = {
        "scores": {k: 0.1 for k in s.OLD},
        "stress": {k: {"switch": 3} for k in s.OLD},
    }
    s.audit(sample["scores"], sample["stress"], sample)
    with pytest.raises(ValueError):
        s.audit(
            sample["scores"], sample["stress"] | {"late.self": {"switch": 4}}, sample
        )
