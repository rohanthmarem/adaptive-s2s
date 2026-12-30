from copy import deepcopy

import numpy as np
import pytest

from scripts import v6_crosswave_score as score


def packet(ce=-0.011, accuracy=0.002):
    return {
        k: {
            "listener_ce": {"delta": ce, "ci": [-0.015, -0.003], "valid": 10000},
            "majority_accuracy": {
                "delta": accuracy,
                "ci": [-0.010, 0.010],
                "valid": 10000,
            },
        }
        for k in (*score.DOMAINS, "equal_domain")
    }


def contrasts():
    return {key: packet() for key in score.comparisons()}


def test_correct_comparator_for_last_slot_and_all_controls():
    rows = contrasts()
    assert set(score.DOMAINS) == {"cremad", "ravdess", "italian"}
    assert len(score.conditions()) == 24
    assert set(rows) == {
        "cross.empty",
        "cross.repeated_current",
        "cross.foreign",
        "cross.shuffled",
        "xraw.self",
        "depth15.self",
        "depth18.self",
        "late.self",
        "gated.self",
        "aligned.self",
        "acted.self",
        "pair.self",
        "wide.self",
        "earlier.self",
    }
    result = score.gates(rows, packet(), 10000)
    assert result["passed"] and all(result["attribution"].values())
    direct = packet()
    direct["equal_domain"]["listener_ce"]["ci"][1] = 0
    assert not score.gates(rows, direct, 10000)["attribution"]["depth"]


@pytest.mark.parametrize(
    "key", ["late.self", "gated.self", "acted.self", "aligned.self", "pair.self"]
)
def test_ci_touching_zero_fails_evidence(key):
    rows = contrasts()
    rows[key]["equal_domain"]["listener_ce"]["ci"][1] = 0
    assert not score.gates(rows, packet(), 10000)["passed"]


@pytest.mark.parametrize(
    "key,claim",
    [
        ("cross.shuffled", "current_signal"),
        ("cross.empty", "history"),
        ("cross.foreign", "history"),
        ("cross.repeated_current", "history"),
        ("xraw.self", "adaptation"),
    ],
)
def test_control_only_determines_corresponding_attribution(key, claim):
    rows = contrasts()
    rows[key]["equal_domain"]["listener_ce"]["ci"][1] = 0.004
    result = score.gates(rows, packet(), 10000)
    assert result["passed"] and not result["attribution"][claim]


@pytest.mark.parametrize("mode", ["tie", "majority", "margin"])
def test_late_retention_guard(mode):
    rows = contrasts()
    late = rows["late.self"]
    if mode == "tie":
        for key in score.DOMAINS[:2]:
            late[key]["listener_ce"].update(delta=0, ci=[-0.002, 0.003])
    if mode == "majority":
        late["equal_domain"]["majority_accuracy"]["delta"] = -0.0051
    if mode == "margin":
        late["equal_domain"]["listener_ce"]["delta"] = -0.0099
    assert not score.gates(rows, packet(), 10000)["passed"]


@pytest.mark.parametrize(
    "mode", ["missing", "nonfinite", "missing_domain", "short", "depth", "key"]
)
def test_incomplete_support(mode):
    rows = contrasts()
    depth = deepcopy(rows["depth15.self"])
    if mode == "missing":
        del rows["cross.foreign"]
    if mode == "nonfinite":
        rows["gated.self"]["cremad"]["listener_ce"]["ci"][1] = np.inf
    if mode == "missing_domain":
        del rows["late.self"]["ravdess"]
    if mode == "depth":
        depth["italian"]["majority_accuracy"]["valid"] = 9999
    if mode == "key":
        rows["added"] = packet()
    with pytest.raises(ValueError):
        score.gates(rows, depth, 9999 if mode == "short" else 10000)


def test_private_shift_logit_integrity(tmp_path):
    path = tmp_path / "raw.npz"
    logits = np.zeros((3, 8, 10, 8), np.float32)
    np.savez(path, logits=logits)
    receipt = {"shape": list(logits.shape), "sha": score.digest(path)}
    np.testing.assert_array_equal(score.read_shift(path, receipt), logits)
    logits[0, 2, 3, 1] = np.inf
    np.savez(path, logits=logits)
    with pytest.raises(ValueError):
        score.read_shift(path, receipt)
    receipt["sha"] = score.digest(path)
    with pytest.raises(ValueError):
        score.read_shift(path, receipt)
