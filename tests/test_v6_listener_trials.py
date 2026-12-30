import json
from pathlib import Path

import pytest

from scripts import v6_listener_trials as charts

ROOT = Path("experiments/encoder_v6")


@pytest.fixture(scope="module")
def pages():
    views = charts.panels(ROOT)
    by_id = {item["id"]: item for item in views}
    ids = [key for keys in charts.SUITES.values() for key in keys]
    assert sorted(ids) == sorted(by_id) and len(ids) == len(views)
    assert "/Users/" not in json.dumps(views, allow_nan=False)
    for view in views:
        assert view["baseline"] in {row["id"] for row in view["rows"]}
        assert len({row["id"] for row in view["rows"]}) == len(view["rows"])
        for row in view["rows"]:
            assert len(row["values"]) == len(view["metrics"])
            if view["unit"] == "percent":
                assert all(0 <= v <= 1 for v in row["values"])
    return by_id


def values(pages, view, model):
    return next(r["values"] for r in pages[view]["rows"] if r["id"] == model)


def test_equal_weight_per_corpus_and_matched_baseline(pages):
    assert values(pages, "listen_ablations", "late")[0] == pytest.approx(1.111250923)
    assert values(pages, "listen_majorities", "late")[0] == pytest.approx(0.839863798)
    for tag, key in (
        ("listen_ablations", "listener_ce"),
        ("listen_majorities", "majority_accuracy"),
    ):
        report = json.loads((ROOT / "moment_attention_test.json").read_text())["single"]
        expected = report["scores"]["ordered.self"]
        row = values(pages, tag, "ordered")
        assert row[1:] == [expected[k][key] for k in ("cremad", "ravdess", "italian")]
        assert row[0] == pytest.approx(sum(row[1:]) / 3)
    assert values(pages, "listen_majorities", "split")[0] == pytest.approx(0.83173119)
    assert pages["listen_ablations"]["unit"] == "loss"


def test_gain_compares_both_replies_and_swapped_pair(pages):
    assert values(pages, "reply_gain", "gain") == [16 / 107, 1 / 71]
    assert values(pages, "reply_gain", "hard") == [12 / 107, 1 / 71]
    assert values(pages, "reply_gain", "swap")[0] == 16 / 107


def test_keep_all_actions_including_negative_payoff(pages):
    view = pages["audition_payoff"]
    assert view["unit"] == "utility" and view["baseline"] == "again"
    assert len(view["rows"]) == 16
    assert values(pages, "audition_payoff", "again") == pytest.approx([0.4, 0.4])
    assert values(pages, "audition_payoff", "logits")[1] == pytest.approx(
        -0.0451, abs=0.00005
    )
    assert values(pages, "audition_invalid", "full") == [117 / 8640, 223 / 2400]
    assert values(pages, "audition_payoff", "full") == pytest.approx(
        [0.2598, 0.0869], abs=0.00005
    )


def test_warm_median_and_missed_deadlines(pages):
    assert pages["d56_audio"]["unit"] == "ms"
    assert values(pages, "d56_audio", "tiles")[0] == pytest.approx(1571.9790415)
    assert values(pages, "d56_audio", "control")[0] == pytest.approx(1676.872125)
    assert values(pages, "d57_schedule", "listen")[:2] == [45 / 392, 2 / 392]
    assert values(pages, "d57_schedule", "wait")[:2] == [47 / 392, 5 / 392]


def test_refuse_modified_source(tmp_path):
    key = "moment_attention_test.json"
    (tmp_path / key).write_bytes((ROOT / key).read_bytes() + b" ")
    with pytest.raises(ValueError, match="Changed measurement"):
        charts.pinned(tmp_path, key)


def test_signed_payoff_does_not_relax_other_scores():
    with pytest.raises(ValueError):
        charts.entry("bad", "Rate", [-0.004])
    with pytest.raises(ValueError):
        charts.entry("bad", "Payoff", [float("inf")], signed=True)
