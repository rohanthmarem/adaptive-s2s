import numpy as np
import pytest

from scripts import v6_perceived_voice_score as score


def panel():
    return {
        key: {
            d: {
                "listener_ce": {
                    "delta": -0.015,
                    "ci": [-0.022, -0.002],
                    "valid": 10000,
                },
                "majority_accuracy": {"delta": 0.0},
            }
            for d in (*score.fit.DOMAINS, "equal_domain")
        }
        for key in score.comparisons()
    }


def test_registered_coverage_and_evidence_labels():
    decision = score.gates(panel())
    assert decision["passed"] and decision["depth"] and decision["conditional"]
    assert not decision["causal_size"] and not decision["deploy"]
    assert decision["wins"] == 3
    labels = score.conditions()
    assert len(labels) == len(set(labels)) == 32
    assert {k for k in labels if k.endswith(".self")} == {
        "contrast.self",
        "individual.self",
        "assigned.self",
        "scrambled.self",
        "earlier.self",
        "previous.self",
        "late.self",
        "pair.self",
        "gated.self",
        "wide.self",
        "small.self",
    }
    assert set(score.comparisons()) == {
        k
        for k in labels
        if k != "contrast.self" and (k.startswith("contrast.") or k.endswith(".self"))
    }
    full = {k: dict.fromkeys(score.fit.DOMAINS) for k in labels}
    score.require(full)
    full["contrast.self"].pop("ravdess")
    with pytest.raises(ValueError):
        score.require(full)


@pytest.mark.parametrize("weak", score.comparisons())
def test_interval_touching_zero(weak):
    trials = panel()
    trials[weak]["equal_domain"]["listener_ce"]["ci"][1] = 0
    result = score.gates(trials)
    passed = weak not in {
        "late.self",
        "previous.self",
        "assigned.self",
        "scrambled.self",
        "contrast.foreign",
        "contrast.empty",
    }
    assert result["passed"] == passed
    assert result["depth"] == (passed and weak != "earlier.self")
    assert result["conditional"] == (passed and weak != "individual.self")


@pytest.mark.parametrize(
    "fault",
    ["small", "majority", "single", "missing", "nan", "invalid", "zero", "corpus"],
)
def test_main_veto_also_forbids_secondary_claims(fault):
    trials = panel()
    ref = trials["late.self"]
    mean = ref["equal_domain"]
    if fault == "small":
        mean["listener_ce"]["delta"] = -0.004999
    if fault == "majority":
        mean["majority_accuracy"]["delta"] = -1e-9
    if fault == "single":
        for d in score.fit.DOMAINS[:2]:
            ref[d]["listener_ce"].update(delta=0.0, ci=[-0.001, 0.001])
    if fault == "zero":
        mean["listener_ce"].update(delta=-0.005, ci=[-0.015, -1e-12])
        assert score.gates(trials)["passed"]
        return
    if fault == "missing":
        del trials["individual.self"]
    if fault == "nan":
        mean["majority_accuracy"]["delta"] = np.nan
    if fault == "invalid":
        ref["cremad"]["listener_ce"]["valid"] = 9999
    if fault == "corpus":
        del trials["gated.self"]["ravdess"]
    if fault in {"missing", "nan", "invalid", "corpus"}:
        with pytest.raises(ValueError):
            score.gates(trials)
        return
    result = score.gates(trials)
    assert not (result["passed"] or result["depth"] or result["conditional"])


def test_old_predictions_must_retain_exact_cohort_and_lineage(monkeypatch):
    record = {"trajectory": {"cremad": "original"}, "baseline": "deep"}
    source = {"trajectory": record["trajectory"], "fit": "prior"}
    monkeypatch.setattr(score, "committed", lambda _: source)
    monkeypatch.setattr(score.pool, "sha", lambda _: "deep")
    monkeypatch.setattr(
        score.earlier,
        "methods",
        lambda *_: (
            (key, "cremad", None)
            for key in (
                "pair.self",
                "earlier.self",
                "small.self",
                "late.self",
                "gated.self",
                "wide.self",
            )
        ),
    )
    assert [k for k, _, _ in score.controls({}, record)] == [
        "pair.self",
        "small.self",
        "gated.self",
        "wide.self",
    ]
    for patch in [{"baseline": "changed"}, {"trajectory": {}}]:
        with pytest.raises(ValueError):
            list(score.controls({}, record | patch))
