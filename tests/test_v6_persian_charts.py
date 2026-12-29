import json
from pathlib import Path

import pytest

from scripts import v6_persian_charts as charts

ROOT = Path("experiments/encoder_v6")


def test_no_publication_before_grading(tmp_path):
    assert charts.panels(tmp_path) == []


def test_split_changes_have_separate_denominators():
    record = charts.read(ROOT, "persian_probe_test")
    shown = {p["id"]: p for p in charts.panels(ROOT)}
    assert set(shown) == {
        "shemo_speaker",
        "shemo_model_recall",
        "shemo_clip",
        "shemo_provided",
        "shemo_balanced",
    }
    for mode in ("speaker", "clip", "provided"):
        page = shown["shemo_" + mode]
        data = record["metrics"][mode]
        assert page["baseline"] == "mv_wide"
        assert page["metrics"] == ["Mean recall", "Accuracy", "Weighted F1"]
        assert len(page["rows"]) == 8
        for row in page["rows"]:
            item = data["models"][row["id"]]
            assert row["values"] == [item[k] for k in ("uar", "accuracy", "wf1")]
            assert str(data["sample_count"]) in row["detail"]
            if row["id"] != "gated":
                effect = data["gated_minus"][row["id"]]
                assert all(
                    f"{x * 100:+.2f}" in row["detail"]
                    for x in [effect["delta"], *effect["interval"]]
                )
    assert len(shown["shemo_model_recall"]["metrics"]) == 6
    assert all(
        r["values"] == record["metrics"]["speaker"]["models"][r["id"]]["recall"]
        for r in shown["shemo_model_recall"]["rows"]
    )
    assert all(
        r["values"] == record["metrics"]["speaker"]["models"][r["id"]]["seed_uar"]
        for r in shown["shemo_balanced"]["rows"]
    )
    assert all("paper" not in {r["id"] for r in p["rows"]} for p in shown.values())


@pytest.mark.parametrize(
    "change",
    [
        "overlap",
        "speaker",
        "empty",
        "duplicate",
        "fold",
        "count",
        "denom",
        "order",
        "reference",
        "class",
        "precision",
        "mean",
        "negative",
        "seed",
        "ci",
        "report",
        "seal",
        "raw",
        "delta",
        "population",
        "supplied",
        "paper",
        "swap",
        "clips",
        "promote",
        "metric",
        "cutoff",
    ],
)
def test_stale_or_misleading_comparisons_rejected(tmp_path, change):
    for item in charts.FILES:
        file = item + ".json"
        (tmp_path / file).write_bytes((ROOT / file).read_bytes())
    key = tmp_path / "persian_probe_test.json"
    data = json.loads(key.read_bytes())
    result = data["metrics"]["speaker"]
    fit = result["models"]["gated"]
    ref = result["gated_minus"]["teacher"]
    if change == "overlap":
        result["folds"][0]["shared_fit_test_speakers"] = 1
    if change == "speaker":
        result["speakers"] -= 1
    if change == "empty":
        result["by_class"][0] = 0
    if change == "duplicate":
        data["metrics"]["clip"]["order"] = result["order"]
    if change == "fold":
        result["folds"].pop()
    if change == "count":
        result["folds"][0]["support"][0][1] += 1
    if change == "denom":
        result["sample_count"] += 2
    if change == "order":
        data["order"].reverse()
    if change == "reference":
        ref["seed"][0] += 0.01
    if change == "class":
        fit["recall"][0] += 0.1
    if change == "precision":
        fit["accuracy"] -= 0.01
    if change == "mean":
        fit["uar"] -= 0.01
    if change == "negative":
        fit["confusion"][0][0] = -1
    if change == "seed":
        fit["seed_uar"].pop()
    if change == "ci":
        ref["interval"] = [0.5, -0.5]
    if change == "report":
        data["source"] = "0" * 64
    if change == "seal":
        data["protocol"] = "0" * 64
    if change == "raw":
        (tmp_path / "persian_probe_inputs.json").write_text("{}")
    if change == "delta":
        ref["delta"] += 0.1
    if change == "population":
        data["seen_earlier"] = 0
    if change == "supplied":
        data["metrics"]["provided"]["folds"][0]["speakers_by_role"] = [66, 9, 12]
    if change == "paper":
        data["paper"]["ua"] = 77
    if change == "swap":
        data["metrics"]["clip"], data["metrics"]["speaker"] = result, data["metrics"]["clip"]
    if change == "clips":
        data["metrics"]["clip"]["folds"][0]["shared_fit_test_speakers"] = 0
    if change == "promote":
        data["deploy"] = True
    if change == "metric":
        fit["wf1"] = 2
    if change == "cutoff":
        data["passed"] = not data["passed"]
    key.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        charts.panels(tmp_path)
