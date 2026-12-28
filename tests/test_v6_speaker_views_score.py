import numpy as np
import pytest

from scripts import v6_speaker_views_score as score


def contrasts():
    spec = score.PLAN["claims"]
    return {
        key: {
            name: {
                "listener_ce": {
                    "delta": -0.025,
                    "ci": [-0.03, -0.02],
                    "valid": score.ref.PLAN["repeats"],
                }
            }
            for name in (*score.bank.DOMAINS, "equal_domain")
        }
        for key in spec["lower_95_vs"] + spec["challenge_comparisons"]
    }


def change(data, arm, gap, interval, domain="equal_domain"):
    data[arm][domain]["listener_ce"].update({"delta": gap, "ci": interval})


def test_material_main_gate_and_two_independent_attribution_tests():
    values = contrasts()
    out = score.gates(values)
    assert out["passed"] and out["depth"] and out["width"] and out["history"]
    change(values, "continued.self", -0.001, [-0.01, 0.002])
    assert not score.gates(values)["width"]
    assert score.gates(values)["passed"]
    change(values, "top.self", -0.004, [-0.009, 0.001])
    assert not score.gates(values)["depth"]
    assert score.gates(values)["passed"]
    for target in ("wide.foreign", "wide.empty"):
        changed = contrasts()
        change(changed, target, -0.001, [-0.002, 0.0])
        assert not score.gates(changed)["history"]
        assert not score.gates(changed)["passed"]
    for key in ("small.self", "guided_medium232.self"):
        trial = contrasts()
        change(trial, key, -0.0199, [-0.024, -0.012])
        assert not score.gates(trial)["passed"]
        change(trial, key, -0.020, [-0.03, -0.012])
        assert score.gates(trial)["passed"]
        for domain in ("ravdess", "cremad"):
            change(trial, key, 0.001, [-0.01, 0.01], domain)
        assert not score.gates(trial)["passed"]
    change(values, "wide_delta.self", -0.004, [-0.01, -0.0001])
    assert not score.gates(values)["passed"]


def test_do_not_accept_missing_or_wrong_order_contrasts():
    data = contrasts()
    data.pop("top.self")
    with pytest.raises(ValueError):
        score.gates(data)
    for update in ({"valid": 30}, {"ci": [np.nan, 0]}, {"ci": [-0.01, -0.03]}, {"delta": -0.99}):
        changed = contrasts()
        changed["small.self"]["ravdess"]["listener_ce"].update(update)
        with pytest.raises(ValueError):
            score.gates(changed)


def test_only_average_calibrated_logits_over_seed_before_probabilities(monkeypatch):
    preds = np.arange(3 * 2 * 4 * 8).reshape(3, 2, 4, 8).astype(np.float32)
    hist = np.full((2, 4, 8), -1)
    monkeypatch.setattr(score.ref, "reduce_predictions", lambda d, p, h, z: (z.shape, z))
    expected = score.reduce_both("italian", None, hist, preds)
    np.testing.assert_array_equal(expected["single"][1], preds)
    np.testing.assert_allclose(expected["ensemble"][1], preds.mean(axis=0, keepdims=True))
    with pytest.raises(ValueError):
        score.reduce_both("italian", None, hist, preds[:2])
    with pytest.raises(ValueError):
        score.reduce_both("italian", None, hist, preds[:, :1])
    with pytest.raises(ValueError):
        score.reduce_both("italian", None, hist, preds * np.nan)
