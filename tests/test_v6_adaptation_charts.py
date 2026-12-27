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
