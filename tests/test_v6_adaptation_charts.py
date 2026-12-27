import json
from copy import deepcopy
from pathlib import Path

import pytest

from scripts import v6_adaptation_charts as charts


def result(name):
    return json.loads(Path("experiments/encoder_v6", name + ".json").read_bytes())


def test_two_seed_panel_keeps_actual_and_mixed_votes_distinct():
    scores = result("adaptation_test")
    accuracy, loss, domains = charts.adapted(scores)
    by_name = {r["id"]: r for r in accuracy["rows"]}
    assert by_name["wide.all"]["values"][0] == pytest.approx(0.7555572265776604)
    assert accuracy["baseline"] == "continued.all"
    assert (
        by_name["wide.all"]["paired"][0]
        == scores["paired"]["wide.all-continued.all"]["majority"]["ci"]
    )
    first = next(row for row in loss["rows"] if row["id"] == "wide.all")
    assert first["values"][:2] == pytest.approx([1.375918544361282, 1.0812], abs=0.0001)
    assert domains["unit"] == "loss"
    for missing in ("legacy_ce", "majority"):
        damaged = deepcopy(scores)
        damaged["arms"]["wide.all"][missing]["n"] -= 1
        with pytest.raises(ValueError):
            charts.adapted(damaged)


def test_paired_claim_requires_correct_sign_and_cohort():
    altered = result("adaptation_test")
    altered["paired"]["wide.all-continued.all"]["listener_ce"]["mean"] *= -1
    with pytest.raises(ValueError):
        charts.adapted(altered)


def test_depth_exits_display_actual_parameters_and_unseen_transfer():
    data = result("depth_test")
    risk, exits, italian = charts.depth(data)
    assert risk["unit"] == italian["unit"] == "loss"
    rows = {r["id"]: r for r in exits["rows"]}
    assert "48.52M" in rows["wide.exit"]["label"]
    assert rows["wide.exit"]["values"][0] < rows["wide.last"]["values"][0]
    assert len(italian["rows"]) == 13
    assert italian["rows"][-1]["id"] == "uniform"
    assert italian["rows"][-1]["values"][0] == pytest.approx(1.94591)
    broken = deepcopy(data)
    broken["arms"]["wide.exit"]["layers"] = 12
    with pytest.raises(ValueError):
        charts.depth(broken)
    broken = deepcopy(data)
    broken["samples"]["italian"]["actors"] += 1
    with pytest.raises(ValueError):
        charts.depth(broken)


def test_deployed_depth_keeps_the_latency_and_risk_comparators():
    record = result("depth_runtime_test")
    speed, risk = charts.deployed(record)
    assert speed["baseline"] == risk["baseline"] == "wide.last"
    assert speed["unit"] == "ms"
    assert speed["rows"][0]["values"][0] == pytest.approx(77.275214089 * 1000 / 1776)
    assert speed["rows"][0]["values"][2] == pytest.approx(1.46609835)
    assert risk["rows"][0]["values"][0] == pytest.approx(1.224723)
    assert (
        risk["rows"][0]["paired"][0]
        == record["paired"]["wide.middle-wide.last"]["source_risk"]["ci"]
    )
    assert risk["rows"][-1]["paired"][0][1] < 0
    assert all("80 ms" in r["detail"] for r in speed["rows"])
    for path, value in [
        (("models", "wide.middle", "timing", "files"), 1775),
        (("models", "wide.last", "timing", "ticks"), 3),
        (("models", "wide.middle", "timing", "tick_ms", "p95"), 0.01),
        (("models", "wide.middle", "risk"), 2.3),
        (("ratios", "wide.middle-wide.last", "ratio"), 0.2),
        (("ratios", "wide.middle-wide.last", "blocks"), 221),
        (("paired", "wide.middle-wide.last", "source_risk", "value"), 0.1),
    ]:
        copy = deepcopy(record)
        item = copy
        for key in path[:-1]:
            item = item[key]
        item[path[-1]] = value
        with pytest.raises(ValueError):
            charts.deployed(copy)


def test_listener_capacity_tracks_individual_domains_and_label_sources():
    doc = result("listener_growth_test")
    loss, votes, transfer = charts.growth(doc)
    assert all(x["baseline"] == "mixed.matched" for x in (loss, votes, transfer))
    assert [c["id"] for c in loss["rows"]] == [
        "listener_fixed",
        "english.matched",
        "english.grown",
        "mixed.matched",
        "mixed.grown",
    ]
    assert loss["rows"][-1]["values"] == pytest.approx(
        [1.15177, 1.18623, 1.08567, 1.18339], abs=0.00001
    )
    assert (
        loss["rows"][-1]["paired"][0]
        == doc["effects"]["mixed.grown-mixed.matched"]["equal_domain"]["listener_ce"]["ci"]
    )
    assert votes["rows"][-1]["values"] == pytest.approx([0.674163, 0.735303, 0.701149], abs=0.00001)
    assert transfer["rows"][-1]["values"][0] == pytest.approx(1.135981)
    assert all(x["intervals"] == [None] * len(x["values"]) for x in transfer["rows"])


@pytest.mark.parametrize(
    "fault", ["seed", "votes", "criteria", "means", "interval", "labels", "defaults", "boredom"]
)
def test_growth_charts_require_paired_receipts_and_correct_subsets(fault):
    doc = result("listener_growth_test")
    if fault == "seed":
        doc["runs"].pop("english.grown.51701")
    if fault == "votes":
        doc["cohorts"]["italian"]["named"] -= 1
    if fault == "criteria":
        doc["criteria"]["better_every_domain"] = True
    if fault == "means":
        doc["means"]["mixed.grown"]["italian"]["listener_ce"] -= 0.01
    if fault == "interval":
        doc["effects"]["mixed.grown-mixed.matched"]["ravdess"]["listener_ce"]["ci"] = [0.3, -0.3]
    if fault == "labels":
        doc["cohorts"]["italian"]["majority"] += 1
    if fault == "defaults":
        doc["published_default"] = True
    if fault == "boredom":
        doc["cohorts"]["emodb"]["boredom"] -= 1
    with pytest.raises(ValueError):
        charts.growth(doc)
