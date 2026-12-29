import numpy as np
import pytest

from scripts import v6_listener_attention_score as score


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


def test_attention_is_only_credited_when_it_beats_both_untrained_controls():
    rows = contrasts()
    grade = score.gates(rows)
    assert grade["passed"] and grade["attention"] and grade["layers"] and grade["history"]
    for intervention, name, primary in (
        ("uniform.self", "attention", True),
        ("random.self", "attention", True),
        ("no_wave.self", "layers", False),
        ("no_wide.self", "layers", False),
        ("wide.empty", "history", True),
        ("wide.foreign", "history", True),
    ):
        rows = contrasts()
        change(rows, intervention, -0.01, [-0.02, 0.0])
        grade = score.gates(rows)
        assert not grade[name]
        assert grade["passed"] != primary
    rows = contrasts()
    change(rows, "views_wide.self", 0.01, [0.005, 0.015])
    assert score.gates(rows)["passed"]
    assert not score.gates(rows)["supported"]["views_wide.self"]


def test_material_gains_require_two_real_wins_and_an_increment_over_earlier_encoder():
    for key in ("guided_medium232.self", "small.self"):
        rows = contrasts()
        change(rows, key, -0.019, [-0.03, -0.01])
        assert not score.gates(rows)["passed"]
        change(rows, key, -0.020, [-0.03, -0.01])
        assert score.gates(rows)["passed"]
        for domain in ("ravdess", "italian"):
            change(rows, key, 0, [-0.02, 0.013], domain)
        assert not score.gates(rows)["passed"]
    rows = contrasts()
    change(rows, "wide_delta.self", -0.004, [-0.01, -0.001])
    assert not score.gates(rows)["passed"]


def test_do_not_accept_missing_or_wrong_order_contrasts():
    data = contrasts()
    data.pop("views_wide.self")
    with pytest.raises(ValueError):
        score.gates(data)
    for update in ({"valid": 30}, {"ci": [np.nan, 0]}, {"ci": [-0.01, -0.03]}, {"delta": -0.99}):
        changed = contrasts()
        changed["small.self"]["ravdess"]["listener_ce"].update(update)
        with pytest.raises(ValueError):
            score.gates(changed)


def test_snapshot_reuse_rejects_changed_values_or_changed_dimensions(tmp_path):
    x = np.arange(3 * 4 * 2 * 5 * 8).reshape(3, 4, 2, 5, 8).astype(np.float32)
    path = tmp_path / "model.npz"
    np.savez(path, logits=x)
    row = {"sha": score.digest(path), "shape": list(x.shape)}
    np.testing.assert_array_equal(score.matrix(path, row), x)
    for bad in (row | {"sha": "0" * 64}, row | {"shape": list(x.shape[1:])}):
        with pytest.raises(ValueError):
            score.matrix(path, bad)
    x[0, 0, 0, 0, 0] = np.nan
    np.savez(path, logits=x)
    with pytest.raises(ValueError):
        score.matrix(path, row | {"sha": score.digest(path)})
