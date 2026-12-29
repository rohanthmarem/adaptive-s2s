import numpy as np
import pytest

from scripts import v6_gated_score as score


def contrasts():
    controls = (
        [k + ".self" for k in score.fit.ARMS if k != "gated"]
        + ["gated.empty", "gated.foreign", "gated.repeated_current"]
        + score.PLAN["prior"]
    )
    return {
        key: {
            domain: {"listener_ce": {"delta": -0.03, "ci": [-0.05, -0.01], "valid": 10000}}
            for domain in (*score.fit.DOMAINS, "equal_domain")
        }
        for key in controls
    }


def update(values, key, gap, lower, upper, domain="equal_domain"):
    values[key][domain]["listener_ce"].update(delta=gap, ci=[lower, upper])


def test_primary_and_attribution_are_separate_decisions():
    rows = contrasts()
    valid = score.gates(rows)
    assert valid["passed"] and valid["depth"] and valid["adaptation"]
    assert valid["wins"] == 3 and not valid["causal_scale"]
    for name, property_name in [("raw.self", "adaptation"), ("shallow.self", "depth")]:
        rows = contrasts()
        update(rows, name, -0.005, -0.05, 0.005)
        assert not score.gates(rows)[property_name]
        assert score.gates(rows)["passed"]
    update(rows, "wide.self", -0.01999, -0.035, -0.004)
    assert not score.gates(rows)["passed"]
    update(rows, "wide.self", -0.02, -0.035, -0.004)
    assert score.gates(rows)["passed"]
    for domain in ("ravdess", "cremad"):
        update(rows, "wide.self", 0.02, -0.03, 0.07, domain)
    assert score.gates(rows)["wins"] == 1
    assert not score.gates(rows)["passed"]


@pytest.mark.parametrize(
    "key", ["wide.self", "guided_medium232.self", "gated.empty", "gated.foreign"]
)
def test_positive_lower_bounds_are_strict(key):
    rows = contrasts()
    update(rows, key, -0.03, -0.05, 0)
    assert not score.gates(rows)["passed"]


@pytest.mark.parametrize("field", ["unknown", "omitted", "domain", "ci", "nan", "draws"])
def test_incomplete_or_invalid_interval_cannot_pass(field):
    values = contrasts()
    x = values["wide.self"]
    if field == "unknown":
        values["other"] = x
    if field == "omitted":
        values.pop("late.self")
    if field == "domain":
        x.pop("italian")
    if field == "ci":
        update(values, "wide.self", -0.03, 0.04, -0.05)
    if field == "nan":
        update(values, "wide.self", np.nan, -0.06, 0.07)
    if field == "draws":
        x["ravdess"]["listener_ce"]["valid"] -= 1
    with pytest.raises(ValueError):
        score.gates(values)


def test_duplicate_or_omitted_inputs_cannot_replace_controls():
    arms = score.conditions()
    assert len(set(arms)) == len(arms) == 35
    assert score.PLAN["primary"] == "gated.self"
    for name in (
        "guided_medium232.self",
        "small.self",
        "wide.self",
        "gated.self",
        "raw.self",
        "gated.repeated_current",
    ):
        assert name in arms
    complete = {key: {domain: 1 for domain in score.fit.DOMAINS} for key in arms}
    score.require(complete)
    for row in [{"foo": {}}, complete | {"gated.self": {"ravdess": 1}}, complete | {"raw": {}}]:
        with pytest.raises(ValueError):
            score.require(row)


@pytest.mark.parametrize("change", ["shape", "sha", "key", "missing", "dtype", "finite"])
def test_load_only_exact_predictions(tmp_path, change):
    path = tmp_path / "prediction.npz"
    z = np.zeros((3, 4, 2, 48, 8), np.float32)
    np.savez(path, logits=z)
    ref = {"sha": score.digest(path), "shape": list(z.shape)}
    np.testing.assert_array_equal(score.load(path, ref), z)
    if change == "shape":
        ref["shape"][1] = 3
    if change == "sha":
        ref["sha"] = "1" * 64
    if change in ("key", "missing", "dtype", "finite"):
        packet = (
            {"logits": z, "labels": z}
            if change == "key"
            else {"logits": z[:2]}
            if change == "missing"
            else {"logits": z.astype(np.float64)}
            if change == "dtype"
            else {"logits": z * np.nan}
        )
        np.savez(path, **packet)
        ref["sha"] = score.digest(path)
        ref["shape"] = list(packet["logits"].shape)
    with pytest.raises(ValueError):
        score.load(path, ref)
