from unittest.mock import patch

import pytest

from scripts import run_v6_reply_lora as launch
from scripts import v6_decoder_late as late
from scripts import v6_reply_lora_report as report


@pytest.fixture
def archives(monkeypatch, tmp_path):
    monkeypatch.setattr(late, "FORECAST", tmp_path / "decoder_late_predictions.json")
    monkeypatch.setattr(late, "SCORE", tmp_path / "decoder_late_test.json")
    monkeypatch.setattr(launch.ps, "RESULTS", tmp_path)
    return tmp_path


def test_secondary_requires_both_receipts_and_excludes_conflicting_primary(archives):
    assert launch.baseline("large").name == "decoder_scale_predictions.json"
    assert launch.budget("large") == 12240
    late.FORECAST.touch()
    with pytest.raises(ValueError):
        launch.baseline("large")
    late.SCORE.touch()
    assert launch.baseline("large") == late.FORECAST
    assert launch.budget("large") == 37800
    for entry in ("predictions", "test"):
        duplicate = launch.scale.receipt(entry)
        duplicate.touch()
        with pytest.raises(ValueError):
            launch.baseline("large")
        duplicate.unlink()
    late.FORECAST.unlink()
    with pytest.raises(ValueError):
        launch.baseline("large")
    assert launch.budget("small") == 6900
    assert launch.baseline("small").name == "reply_mechanism_predictions.json"


def test_secondary_requires_replay_and_matching_job(archives):
    late.FORECAST.touch()
    late.SCORE.touch()
    frozen = {
        "job": late.JOB,
        "hardware": {"requested": "T4", "compute": "float16"},
        "device": "Tesla T4",
    }
    with (
        patch.object(late, "frozen", return_value=frozen),
        patch.object(late, "capture", return_value=frozen) as captured,
    ):
        assert launch.accelerator_for("large") == "T4"
        captured.return_value = {"job": "elsewhere"}
        with pytest.raises(ValueError):
            launch.accelerator_for("large")
        with (
            patch.object(late, "frozen", return_value={"job": "elsewhere"}),
            pytest.raises(ValueError),
        ):
            launch.accelerator_for("large")


def test_never_extend_original_jobs(archives):
    args = [
        "colab-pool",
        "run",
        "--account",
        "auto",
        "--gpu",
        "T4",
        "--pip",
        "transformers==" + launch.scale.MODEL["libraries"]["transformers"],
        "--study",
        "large",
        "--timeout",
        "37800",
    ]
    with pytest.raises(ValueError):
        launch.runtime(args, "large", "T4")
    late.FORECAST.touch()
    late.SCORE.touch()
    assert launch.runtime(args, "large", "T4")[-1] == "37800"
    with pytest.raises(ValueError):
        launch.runtime(args, "large", "L4")
    with pytest.raises(ValueError):
        launch.runtime(args[:-1] + ["37801"], "large", "T4")


@pytest.mark.parametrize("seconds,within", [(11000, True), (12241, False)])
def test_secondary_never_supplies_a_primary_success(archives, seconds, within):
    quality = {"conditions": {"timing": True}, "passed": True}
    assert report.disposition("large", quality, seconds)["passed"] == within
    assert report.disposition("small", quality, 91)["passed"]
    late.FORECAST.touch()
    late.SCORE.touch()
    actual = report.disposition("large", quality, seconds)
    assert not actual["passed"]
    assert actual["quality"]["passed"]
    assert actual["exploratory"]
    assert actual["within_original_time"] == within
    assert report.disposition("small", quality, 91)["passed"]


def test_frozen_late_score_bound_to_its_lock(archives, monkeypatch):
    for path in (late.FORECAST, late.SCORE):
        path.touch()
    frozen = {"job": late.JOB}
    monkeypatch.setattr(late, "frozen", lambda: frozen)
    monkeypatch.setattr(late, "capture", lambda: frozen)
    monkeypatch.setattr(launch.ps, "committed", lambda p: p.name)
    score = {
        "lock": late.FORECAST.name,
        "design": late.DESIGN.name,
        "gate": {"promote": False, "eligible": False, "time_passed": False},
        "arms": {"paired": {"valid": 1}},
    }
    monkeypatch.setattr(launch.ps, "checked", lambda *args: score)
    root, record, numbers = report.reference("large", {})
    assert record == frozen
    assert root.name == late.JOB
    assert numbers == {"valid": 1}
    score["lock"] = "another"
    with pytest.raises(ValueError):
        report.reference("large", {})
