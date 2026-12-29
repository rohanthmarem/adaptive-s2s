import json
from pathlib import Path

import pytest

from scripts import v6_response_transfer_charts as charts

ROOT = Path("experiments/encoder_v6")


def test_no_results_no_panels(tmp_path):
    assert charts.panels(tmp_path) == []


def test_voice_and_response_counts_are_not_combined():
    shown = {p["id"]: p for p in charts.panels(ROOT)}
    assert set(shown) == {
        "vocal_transfer",
        "vocal_recall",
        "vocal_duration",
        "prompt_pairs",
        "prompt_emotion",
    }
    for name, section, n in (("prompt_pairs", "primary", 71), ("prompt_emotion", "expressive", 44)):
        report = charts.read(ROOT, "prompt_precision_test")
        assert shown[name]["baseline"] == "legacy"
        for row in shown[name]["rows"]:
            item = report["dynamic"]["arms"][row["id"]][section]
            assert row["values"] == [item[k] / n for k in ["both", "free"]]
            assert f"/{n}" in row["detail"]
    report = charts.read(ROOT, "long_speech_test")
    for key in ("vocal_transfer", "vocal_recall", "vocal_duration"):
        assert shown[key]["baseline"] == "wide"
        assert {r["id"] for r in shown[key]["rows"]} == set(report["local"])
    for row in shown["vocal_transfer"]["rows"]:
        item = report["local"][row["id"]]
        assert row["values"] == [item["correct"] / 280, item["weighted_f1"]]
        if row["id"] == "gated":
            assert "+3.21" in row["detail"] and "+13.93" in row["detail"]
    for row in shown["vocal_recall"]["rows"]:
        item = report["local"][row["id"]]
        assert row["values"] == [item["recall"][s] for s in report["columns"][:-1]]
    for row in shown["vocal_duration"]["rows"]:
        item = report["local"][row["id"]]
        assert row["values"] == [x["hits"] / 70 for x in item["duration_quartiles"]]


@pytest.mark.parametrize(
    "study,path",
    [
        ("long_speech", "local.gated.correct"),
        ("long_speech", "local.project.duration_quartiles.0.hits"),
        ("long_speech", "local.gated.confusion.3.6"),
        ("long_speech", "local.pair.recall.happy"),
        ("long_speech", "local.raw.weighted_f1"),
        ("long_speech", "local.small.total"),
        ("long_speech", "effects.gated_minus_wide.wins"),
        ("long_speech", "effects.pair_minus_gated.interval.0"),
        ("long_speech", "per_seed.gated.1"),
        ("long_speech", "screen.passed"),
        ("long_speech", "methods.speaker_ids"),
        ("long_speech", "source.n"),
        ("long_speech", "predictions"),
        ("prompt_precision", "dynamic.arms.wf_gated.primary.both"),
        ("prompt_precision", "dynamic.arms.legacy.expressive.pairs"),
        ("prompt_precision", "cached.arms.wf_gated.expressive.free"),
        ("prompt_precision", "dynamic.arms.permuted.primary.actors"),
        ("prompt_precision", "dynamic.effects.legacy.expressive.free.delta"),
        ("prompt_precision", "template_replay.identical"),
        ("prompt_precision", "matches.direct.pass"),
        ("prompt_precision", "first_rejection"),
        ("prompt_precision", "gate.promote"),
        ("prompt_precision", "lock"),
    ],
)
def test_changed_evidence_cannot_be_displayed(tmp_path, study, path):
    for filename in charts.FILES:
        src = ROOT / (filename + ".json")
        target = tmp_path / src.name
        if filename != study + "_test":
            target.symlink_to(src.resolve())
            continue
        report = charts.read(ROOT, filename)
        cursor = report
        keys = [int(k) if k.isdecimal() else k for k in path.split(".")]
        for k in keys[:-1]:
            cursor = cursor[k]
        value = cursor[keys[-1]]
        cursor[keys[-1]] = (
            not value if type(value) is bool else "0" * 64 if isinstance(value, str) else value + 1
        )
        target.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        charts.panels(tmp_path)
