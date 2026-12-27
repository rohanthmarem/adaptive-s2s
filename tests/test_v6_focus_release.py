import json
from pathlib import Path

import pytest

from scripts import v6_focus_release as study


@pytest.fixture(autouse=True)
def scripts_path(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))


def fixture():
    base = json.loads(
        Path("experiments/encoder_v6/listener_transfer.json").read_bytes()
    )
    proposed = {
        key: {k: row[k] for k in ("duration", "timing", "listeners", "prevalence", study.SHUFFLE)}
        for key, row in base["transfer"]["per_recording"].items()
    }
    return base, proposed


def test_transfer_pairs_each_new_result_against_its_exact_recording():
    original, candidate = fixture()
    comparison = study.compare(original, original, candidate)
    assert comparison["n"] == 13 and comparison["groups"] == 7
    assert comparison["models"]["new"]["delta_ci95"] == [0, 0]
    assert (
        comparison["models"]["new"]["macro"]
        == original["transfer"]["models"]["listeners"]["macro"]
    )
    assert (
        comparison["models"]["duration"]["macro"]
        == original["transfer"]["models"]["duration"]["macro"]
    )


@pytest.mark.parametrize("change", ["recomputed", "duration", "missing", "nan"])
def test_no_missing_or_modified_controls_in_transfer(change):
    frozen, candidate = fixture()
    repeat = json.loads(json.dumps(frozen))
    key = next(iter(candidate))
    if change == "recomputed":
        repeat["recording_peak"]["expanded"]["above_gap"] += 1
    if change == "duration":
        candidate[key]["duration"] += 0.001
    if change == "missing":
        candidate.pop(key)
    if change == "nan":
        candidate[key]["listeners"] = float("nan")
    with pytest.raises(ValueError):
        study.compare(frozen, repeat, candidate)
