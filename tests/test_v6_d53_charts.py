import hashlib
import importlib.util
import json
from copy import deepcopy
from pathlib import Path

import pytest

from scripts import v6_d53_charts as charts
from scripts import v6_d53_receipt as receipt


@pytest.fixture(scope="module")
def summary():
    spec = importlib.util.spec_from_file_location("d53_chart_stubs", "tests/test_decode_d53.py")
    stubs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stubs)
    return receipt.project(stubs.screen(stubs.panel())) | {"causal_replay": True}


def by_arm(page):
    return {r["id"]: r for r in page["rows"]}


def test_chart_population_and_origins(summary):
    pages = {p["id"]: p for p in charts.pages(summary)}
    assert list(pages) == [key for suite in charts.SUITES.values() for key in suite]
    assert set(pages) == {"d53_deadlines", "d53_partition", "d53_excess", "d53_endpoint", "d53_cpu", "d53_preview"}
    assert all(p["baseline"] == "staged" and "staged" in by_arm(p) for p in pages.values())
    assert all(len(p["metrics"]) == len(r["values"]) for p in pages.values() for r in p["rows"])
    assert by_arm(pages["d53_deadlines"])["staged"]["values"][0] == 15 / 392
    assert by_arm(pages["d53_partition"])["staged"]["values"] == [1, 0, 0]
    assert "396" in by_arm(pages["d53_excess"])["early"]["detail"]
    assert pages["d53_preview"]["unit"] == "percent"
    assert by_arm(pages["d53_preview"])["early"]["values"] == [1, 1, 0, 0]
    assert "15/15 launched" in by_arm(pages["d53_preview"])["early"]["detail"]
    assert "wheel" not in by_arm(pages["d53_preview"])
    assert by_arm(pages["d53_cpu"])["early"]["values"][0] == 8
    assert "-110.00 ms" in by_arm(pages["d53_cpu"])["staged"]["detail"]
    assert "ASR" in pages["d53_endpoint"]["label"]


def test_owner_pinned_displaced_misses():
    pages = {p["id"]: p for p in charts.panels(Path("experiments/encoder_v6"))}
    deadlines = by_arm(pages["d53_deadlines"])
    assert [deadlines[arm]["values"][0] for arm in charts.LABELS] == [n / 392 for n in (46, 46, 34, 31)]
    assert "failed" in deadlines["early"]["detail"]
    groups = by_arm(pages["d53_partition"])
    assert groups["staged"]["values"] == [12 / 15, 0, 22 / 362]
    assert groups["early"]["values"] == [5 / 15, 7 / 15, 19 / 362]
    row = by_arm(pages["d53_preview"])["early"]
    assert row["values"] == [1, 1, 0, 0]
    assert "≥8 by scheduled demand" in row["detail"]


def test_only_pinned_summary_is_loaded(tmp_path, monkeypatch, summary):
    root = tmp_path / "encoder_v6"
    root.mkdir()
    assert charts.panels(root) == []
    path = tmp_path / "decode/d53/summary.json"
    path.parent.mkdir(parents=True)
    raw = json.dumps(summary).encode()
    path.write_bytes(raw)
    monkeypatch.setattr(charts, "SHA256", hashlib.sha256(raw).hexdigest())
    assert charts.panels(root) == charts.pages(summary)
    path.write_bytes(raw + b" ")
    with pytest.raises(ValueError):
        charts.panels(root)


@pytest.mark.parametrize("key", ["promotion", "causal_replay", "asr_only", "qualified", "substitution", "origin",
                                 "exposed_inputs", "sample", "early", "identity"])
def test_chart_rejects_scope_drift(summary, key):
    data = deepcopy(summary)
    if key == "sample":
        data["arms"]["staged"]["groups"]["eligible"]["n"] = 16
    elif key == "early":
        data["arms"]["early"]["events"]["private"] += 1
    elif key == "identity":
        data["comparisons"]["wheel"]["identity"] = False
    else:
        data[key] = not data[key]
    with pytest.raises(ValueError):
        charts.pages(data)
