import copy
import json
import shutil
from pathlib import Path

import pytest

from scripts import v6_strategy_charts as charts

ROOT = Path("experiments/encoder_v6")


def test_separate_paired_and_language_panels(tmp_path):
    assert charts.panels(tmp_path) == []
    shown = {item["id"]: item for item in charts.panels(ROOT)}
    assert list(shown) == [
        "action_dev",
        "action_dev_controls",
        "reft_dev",
        "reft_dev_controls",
        "reft_dev_scripts",
    ]
    for key, result, reference in (
        ("action_dev", "action_repeat_validation", "action"),
        ("reft_dev", "thinking_reft_replay_validation", "context"),
    ):
        table = charts.read(ROOT, result)["arms"]
        assert shown[key]["baseline"] == reference
        assert shown[key + "_controls"]["baseline"] == "gated"
        assert set(table) == {row["id"] for row in shown[key]["rows"]}
        for row in shown[key]["rows"]:
            target = table[row["id"]]["routes"]["gated"]["primary"]
            assert row["values"] == [target["both"] / 30, target["free"] / 30]
            assert f"{target['free']}/30" in row["detail"]
        for row in shown[key + "_controls"]["rows"]:
            target = table[reference]["routes"][row["id"]]["primary"]
            assert row["values"] == [target["both"] / 30, target["free"] / 30]
    scripts = shown["reft_dev_scripts"]
    for row in scripts["rows"]:
        blocks = table[row["id"]]["routes"]["gated"]["scripts"]
        assert row["values"] == [blocks[k]["both"] / n for k, n in (("0", 13), ("1", 17))]
        assert "/13" in row["detail"] and "/17" in row["detail"]


@pytest.mark.parametrize(
    "broken",
    [
        "total",
        "expressive",
        "script",
        "clips",
        "gate",
        "targets",
        "drift",
        "missing",
        "order",
        "zero",
        "cohort",
        "checkpoint",
        "original",
        "bypass",
    ],
)
@pytest.mark.parametrize("study", ["action", "reft"])
def test_do_not_mix_folds_or_present_posthoc_as_promoted(study, broken):
    item = copy.deepcopy(charts.read(ROOT, charts.STUDIES[study][0]))
    primary = charts.REFERENCE[study]
    route = item["arms"][primary]["routes"]["gated"]
    if broken == "total":
        route["primary"]["both"] += 1
    if broken == "expressive":
        route["expressive"]["pairs"] = 9
    if broken == "script":
        route["scripts"]["0"]["free"] = 14
    if broken == "clips":
        route["clips"]["recognized"] = 50
    if broken == "gate":
        item["gate"]["passed"] = True
    if broken == "targets":
        item["zero"]["comparisons"] = 15
    if broken == "drift":
        item["zero"]["max_range"] = 0.99
    if broken == "missing":
        del item["arms"][primary]["routes"]["permuted_gated"]
    if broken == "order":
        item["scope"] = "fresh"
    if broken == "zero":
        item["zero"]["greedy_ids_equal"] = False
    if broken == "cohort":
        item["cohort"]["speakers"] = 14
    if broken == "checkpoint":
        item["predictions"] = "0" * 64
    if broken == "original":
        item["plan"] = "0" * 64
    if broken == "bypass":
        item["gate"]["promote"] = True
    with pytest.raises(ValueError):
        charts.validate(ROOT, study, item)


@pytest.mark.parametrize("study", ["action", "reft"])
def test_fail_closed_on_changed_plan(tmp_path, study):
    final, sources = charts.STUDIES[study]
    for name in (final, *sources.values()):
        shutil.copy(ROOT / (name + ".json"), tmp_path)
    path = tmp_path / (sources["plan"] + ".json")
    path.write_text(json.dumps(charts.read(tmp_path, sources["plan"])) + " ")
    with pytest.raises(ValueError):
        charts.panels(tmp_path)
