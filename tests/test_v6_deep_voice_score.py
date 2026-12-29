import numpy as np
import pytest

from scripts import v6_deep_voice_score as score


def panel():
    return {
        k: {
            d: {"listener_ce": {"delta": -0.03, "ci": [-0.05, -0.01], "valid": 10000}}
            for d in (*score.fit.DOMAINS, "equal_domain")
        }
        for k in score.comparisons()
    }


def test_coverage_and_evidence_separate_from_architecture_claim():
    valid = score.gates(panel())
    assert valid["passed"] and valid["depth"] and valid["pairing"] and valid["wins"] == 3
    assert valid["causal_scale"] is False
    keys = score.conditions()
    assert len(keys) == len(set(keys)) == 36
    assert set(score.comparisons()) == {
        k for k in keys if (k.endswith(".self") or k.startswith("pair.")) and k != "pair.self"
    }
    for name in (
        "pair.self",
        "pair.empty",
        "wide.self",
        "aligned.self",
        "acted.self",
        "earlier.self",
        "gated.self",
        "late.self",
        "raw.self",
        "guided_medium232.self",
    ):
        assert name in keys
    all_rows = {k: dict.fromkeys(score.fit.DOMAINS) for k in keys}
    score.require(all_rows)
    all_rows["pair.empty"].pop("ravdess")
    with pytest.raises(ValueError):
        score.require(all_rows)


@pytest.mark.parametrize(
    "key",
    [
        "wide.self",
        "pair.empty",
        "pair.foreign",
        "guided_medium232.self",
        "gated.self",
        "earlier.self",
        "aligned.self",
        "acted.self",
        "late.self",
    ],
)
def test_no_depth_or_pairing_claim_from_favorable_main_effect_alone(key):
    scores = panel()
    scores[key]["equal_domain"]["listener_ce"]["ci"][1] = 0.0
    v = score.gates(scores)
    passes = key not in ("wide.self", "pair.empty", "pair.foreign", "guided_medium232.self")
    assert v["passed"] == passes
    assert v["depth"] == (passes and key not in ("earlier.self", "gated.self"))
    assert v["pairing"] == (passes and key not in ("acted.self", "aligned.self"))


def test_inclusive_minimum_gain_and_strict_corpus_wins():
    scores = panel()
    target = scores["wide.self"]
    target["equal_domain"]["listener_ce"]["delta"] = -0.019999
    assert not score.gates(scores)["passed"]
    target["equal_domain"]["listener_ce"]["delta"] = -0.02
    assert score.gates(scores)["passed"]
    for i, d in enumerate(("cremad", "italian")):
        target[d]["listener_ce"].update(delta=0.0, ci=[-0.001, 0.002])
        assert score.gates(scores)["passed"] == (i == 0)


@pytest.mark.parametrize(
    "defect", ["extra", "missing", "domain", "low", "nan", "reversed", "count", "delta"]
)
def test_complete_and_finite_bootstrap_required(defect):
    scores = panel()
    entry = scores["acted_early.self"]
    v = entry["cremad"]["listener_ce"]
    if defect == "extra":
        scores["foo"] = entry
    elif defect == "missing":
        scores.pop("hybrid.self")
    elif defect == "domain":
        entry.pop("ravdess")
    elif defect == "low":
        v["ci"] = [-0.08, -0.06]
    elif defect == "nan":
        v["ci"] = [np.nan, 0.04]
    elif defect == "reversed":
        v["ci"].reverse()
    elif defect == "count":
        v["valid"] -= 1
    elif defect == "delta":
        v["delta"] = float("inf")
    with pytest.raises(ValueError):
        score.gates(scores)


def test_baseline_replay_cannot_hide_actor_drift(monkeypatch):
    first = {"trajectory": {"test": "A"}, "baseline": "p"}
    monkeypatch.setattr(score.pool, "sha", lambda _: "p")
    monkeypatch.setattr(score, "committed", lambda _: {"trajectory": {"test": "B"}})
    with pytest.raises(ValueError):
        list(score.controls({}, first))
