import json
from pathlib import Path

import pytest


@pytest.fixture
def report(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_progress

    return v6_progress


def test_paper_and_local_results_remain_separate(report):
    data = report.panels()
    clips, people = data[:2]
    assert clips["rows"][0]["values"] == [0.8243, 0.8286, 0.8239]
    assert people["rows"][0]["id"] == "emotion2vec_base"
    assert all(row["id"] != "published" for row in people["rows"])
    assert all(row["intervals"][0] is not None for row in people["rows"])
    assert all("gain67" not in row["id"] for row in clips["rows"])
    assert len({p["id"] for p in data}) == len(data)
    for panel in data:
        assert len({r["id"] for r in panel["rows"]}) == len(panel["rows"])
        for row in panel["rows"]:
            assert len(row["values"]) == len(panel["metrics"]) == len(row["intervals"])
    encoded = json.dumps(data, allow_nan=False)
    assert "/Users/" not in encoded


def test_dashboard_refuses_conflicting_scores(report):
    rows = {}
    report.merge(rows, "v5", (0.6, 0.7))
    report.merge(rows, "v5", (0.6, 0.7))
    with pytest.raises(ValueError, match="v5"):
        report.merge(rows, "v5", (0.7, 0.7))


def test_dashboard_rejects_out_of_range_measurements(report):
    with pytest.raises(ValueError):
        report.row("wrong", [0.6, float("nan")])
    with pytest.raises(ValueError):
        report.row("wrong", [90])


def test_dashboard_output_is_standalone(report, tmp_path):
    page = tmp_path / "summary.html"
    report.build(page)
    text = page.read_text()
    assert "82.43" in text or "0.8243" in text
    assert "<script src=" not in text and "%%REPORT%%" not in text and "%%CAPTIONS%%" not in text
