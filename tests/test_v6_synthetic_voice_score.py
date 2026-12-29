import numpy as np
import pytest

from scripts import v6_synthetic_voice_score as score


def cases(n=6):
    ids = [{k: f"f{i // 2}-{k}" for k in score.fit.probe.NAMES} for i in range(n)]
    earlier = [{"old": ids[i]["sad"], "extra": ids[i]["frustrated"]} for i in range(n)]
    q = {"student": np.eye(5)[np.arange(n) % 5]}
    return q, ids, earlier


def test_assignments_use_only_independent_top_one_and_preserve_prior_selections():
    q, ids, earlier = cases()
    q["student"][1] = 1 / 5
    choices = score.assign(q, ids, earlier, ["old"])
    assert [row["student"] for row in choices] == [
        "f0-neutral",
        "f0-neutral",
        "f1-sad",
        "f1-frustrated",
        "f2-sarcastic",
        "f2-neutral",
    ]
    assert all(
        set(c) == {"old", "student"} and c["old"] == o["old"]
        for c, o in zip(choices, earlier, strict=True)
    )
    assert not any("student" in row for row in earlier)
    q["student"][3] = [0, 1, 0, 0, 0]
    changed = score.assign(q, ids, earlier, ["old"])
    assert [i for i, (a, b) in enumerate(zip(choices, changed, strict=True)) if a != b] == [3]


@pytest.mark.parametrize(
    "issue",
    [
        "count",
        "odd",
        "empty",
        "old",
        "prompt",
        "mismatch",
        "duplicate",
        "probs",
        "nan",
        "negative",
        "wrong",
        "collision",
        "unused",
    ],
)
def test_complete_immutable_grid_required(issue):
    q, ids, earlier = cases(5 if issue == "odd" else 6)
    if issue == "count":
        earlier.pop()
    if issue == "empty":
        q.clear()
    if issue == "old":
        earlier[1].pop("old")
    if issue == "prompt":
        ids[1].pop("sad")
    if issue == "mismatch":
        ids[1]["sad"] = "wrong"
    if issue == "duplicate":
        ids[0]["sad"] = ids[1]["sad"] = ids[0]["neutral"]
    if issue == "probs":
        q["student"][0, :] = 0
    if issue == "nan":
        q["student"][1, 0] = np.nan
    if issue == "negative":
        q["student"][4, :2] = [1, -1]
    if issue == "wrong":
        q["student"] = q["student"][:, :4]
    if issue == "collision":
        q["old"] = q["student"]
    if issue == "unused":
        earlier[-1]["old"] = ids[0]["sad"]
    with pytest.raises(ValueError):
        score.assign(q, ids, earlier, ["old"])


def mock():
    arms = {
        "gated",
        "wide",
        "reassigned",
        "exchanged",
        "pitch_level_clock.original",
        "listener_fixed.pooled",
        "compact",
        "raw",
        "shallow",
    }
    summary = {
        k: {
            "pairs": 220,
            "both": 70,
            "free": 55,
            "invalid": 0,
            "failed": 0,
            "limited": 18,
            "empty": 0,
        }
        for k in arms
    }
    summary["gated"].update({"free": 66, "both": 71})
    effects = {k: {"free": {"delta": 0.05, "interval": [0.001, 0.1]}} for k in arms - {"gated"}}
    return summary, effects


def test_success_on_every_required_comparison():
    s, e = mock()
    assert score.gate(s, e)["passed"]
    assert all(score.gate(s, e)["attribution"].values())
    s["gated"]["both"] = 70
    assert score.gate(s, e)["passed"]


@pytest.mark.parametrize(
    "case",
    [
        "delta",
        "negative",
        "zero",
        "control",
        "rank",
        "older",
        "failed",
        "limited",
        "partial",
        "invalid",
    ],
)
def test_gate_is_strict_and_never_promotes(case):
    s, e = mock()
    if case == "delta":
        e["wide"]["free"]["delta"] = 0.04999
    if case == "negative":
        e["wide"]["free"]["interval"][0] = -0.06
    if case == "zero":
        e["wide"]["free"]["interval"][0] = 0
    if case == "control":
        e["exchanged"]["free"]["interval"][0] = 0
    if case == "rank":
        s["wide"]["both"] = 72
    if case == "older":
        s["listener_fixed.pooled"]["free"] = 67
    if case in ("failed", "invalid"):
        s["gated"][case] = 1
    if case == "limited":
        s["gated"]["limited"] = 19
    if case == "partial":
        s["wide"]["pairs"] = 218
    decision = score.gate(s, e)
    assert not decision["passed"] and not any(decision["attribution"].values())
    assert not decision["promote"]


@pytest.mark.parametrize(
    "name,claim",
    [("raw", "adaptation"), ("shallow", "depth"), ("listener_fixed.pooled", "strong_reference")],
)
def test_specific_attribution_is_separate_from_success(name, claim):
    s, e = mock()
    e[name]["free"]["interval"][0] = 0
    decision = score.gate(s, e)
    assert decision["passed"] and not decision["attribution"][claim]


def test_family_bootstrap_retains_both_sides_and_family_multiplicity():
    outcome = lambda x: {k: int(x) for k in score.previous.METRICS}
    records = {
        "gated": [outcome(v) for v in [1, 0, 1, 1, 0]],
        "wide": [outcome(v) for v in [0, 1, 0, 0, 0]],
    }
    effects = score.compare(records, ["a", "b", "c", "c", "c"])
    assert score.compare(records, ["a", "b", "c", "c", "c"]) == effects
    free = effects["wide"]["free"]
    assert free["delta"] == 0.4 and free["wins"] == 3 and free["losses"] == 1
    assert free["better_families"] == 2 and free["worse_families"] == 1
    np.testing.assert_allclose(free["leave_one_out"], [0, 0.75])
