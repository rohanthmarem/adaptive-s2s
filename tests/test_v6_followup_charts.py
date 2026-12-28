import json
import shutil
from pathlib import Path

import pytest

from scripts import v6_followup_charts as charts

ROOT = Path("experiments/encoder_v6")


def sections():
    data = charts.panels(ROOT)
    assert len(data) == len({s["id"] for s in data})
    return {s["id"]: {r["id"]: r["values"] for r in s["rows"]} for s in data}


def test_preference_both_does_not_count_relative_assignment():
    data = sections()
    assert data["scale_answers"]["paired"] == pytest.approx([27 / 71, 58 / 71, 1 / 71])
    assert data["scale_answers"]["timing"][:2] == pytest.approx([25 / 71, 53 / 71])
    assert data["scale_answers"]["paired_08"][0] == pytest.approx(20 / 71)
    assert data["scale_words"]["paired"][:2] == pytest.approx([13 / 71, 12 / 71])
    assert data["scale_words"]["paired_08"][0] == pytest.approx(28 / 71)
    assert data["scale_words"]["text"] == [0, 0, 1]


def test_grade_over_unique_clips_and_separate_pair_support():
    data = sections()
    assert data["scale_review"]["paired"] == pytest.approx([5 / 110, 27 / 110, 12 / 110])
    assert data["scale_review"]["text"] == pytest.approx([31 / 110, 0, 0])
    assert data["scale_ground"]["timing"][0] == pytest.approx(4 / 71)
    assert data["scale_ground"]["paired"][0] == 0
    assert (
        set(data["scale_review"])
        == set(data["scale_ground"])
        == {"paired", "paired_08", "timing", "text", "shuffled"}
    )


def test_local_russian_repeat_keeps_file_rates_and_reference_separate():
    rows = sections()
    assert rows["russian_probe"]["wide"] == pytest.approx(
        [0.55285714285714, 0.547582762188, 0.54946475518]
    )
    assert rows["russian_probe"]["published"] == pytest.approx([0.6475, 0.6504, 0.6453])
    assert rows["russian_probe"]["emotion2vec_base"][0] == pytest.approx(0.4614285714)
    assert "published" not in rows["russian_rate"]
    assert rows["russian_rate"]["wide"] != rows["russian_rate"]["continued"]
    assert (
        151 * rows["russian_rate"]["wide"][0] + 129 * rows["russian_rate"]["wide"][1]
    ) / 280 == pytest.approx(0.55285714285714)


def test_history_shows_domains_and_lower_is_better():
    doc = sections()["previous_turns"]
    assert doc["none"] == pytest.approx([1.184008973, 1.205778769, 1.134775968, 1.211472182])
    assert doc["conditional"][0] < doc["none"][0]
    assert doc["conditional"][1] > doc["none"][1]


@pytest.mark.parametrize(
    "bad",
    [
        "decoder_late_predictions",
        "decoder_late_plan",
        "../policy/reply_scale/score",
        "resd_predictions",
        "resd_plan",
        "speaker_history_predictions",
    ],
)
def test_mismatched_receipts_are_rejected(tmp_path, bad):
    root = tmp_path / "encoder_v6"
    for stem in charts.FILES:
        path = root / (stem + ".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / (stem + ".json"), path)
    assert charts.panels(root)
    p = root / (bad + ".json")
    data = json.loads(p.read_bytes())
    if bad.endswith("score"):
        data["binding"]["locks"]["test"] = "f" * 64
        p.write_text(json.dumps(data))
    else:
        p.write_bytes(p.read_bytes() + b" ")
    with pytest.raises(ValueError):
        charts.panels(root)


def test_clean_checkout_without_the_optional_scores(tmp_path):
    assert charts.panels(tmp_path) == []
