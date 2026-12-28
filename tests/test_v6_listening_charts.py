import json
import shutil
from pathlib import Path

import pytest

from scripts import v6_listening_charts as charts

ROOT = Path("experiments/encoder_v6")


@pytest.fixture(scope="module")
def rows():
    sections = charts.panels(ROOT)
    assert len(sections) == len({s["id"] for s in sections}) == 15
    for section in sections:
        ids = [r["id"] for r in section["rows"]]
        assert len(set(ids)) == len(ids)
        assert section["baseline"] in ids
    return {s["id"]: {r["id"]: r["values"] for r in s["rows"]} for s in sections}


def test_transfer_same_words_against_distinct_references(rows):
    assert rows["mc_actor"]["wide.shared.12"][0] == pytest.approx(0.37697334)
    assert rows["mc_actor"]["wide.shared.12"][1] == pytest.approx(0.12715586)
    assert rows["mc_actor"]["mixed.matched"][0] == pytest.approx(0.4565, abs=0.0001)
    assert rows["mc_offset"]["wide.shared.12"][:2] == pytest.approx([0.37697, 0.4516], abs=0.0001)
    assert rows["bn_offset"]["wide.shared.12"][:2] == pytest.approx([0.5328, 0.5017], abs=0.0001)
    assert rows["growth_depth"]["deep.paired"] == rows["growth_depth"]["mixed.grown"]
    assert rows["growth_depth"]["deep.plain"][0] == pytest.approx(1.15176584)


def test_personal_panel_never_counts_joint_ranking_as_both_correct(rows):
    assert rows["personal_tone"]["wide"][:2] == [6 / 16, 16 / 16]
    assert rows["personal_tone"]["guided_medium232"][0] == 13 / 16
    assert rows["personal_code"]["codebook_wide_hard"][0] == 5 / 16
    assert rows["personal_code"]["codebook_requested"][0] == 10 / 16


def test_held_readings_separate_tone_likelihood_generation_and_rater(rows):
    assert rows["delivery_rank"]["hard_wide"][:2] == [72 / 220, 47 / 220]
    assert rows["delivery_rank"]["oracle"][:2] == [134 / 220, 86 / 220]
    assert rows["delivery_use"]["wide.all.32677"][:2] == [11 / 220, 1 / 220]
    assert rows["delivery_use"]["oracle"][0] == 16 / 220
    assert rows["pooled_listen"]["continued.all.32677"][:2] == [86 / 220, 120 / 220]
    assert rows["pooled_lm"]["continued.all.32677"][:2] == [64 / 220, 87 / 220]
    assert rows["pooled_lm"]["wide.all.32677"][:2] == [72 / 220, 78 / 220]
    assert rows["pooled_review"]["wide.all.32677.pooled"][:3] == [20 / 220, 3 / 220, 1 / 220]
    assert rows["pooled_review"]["wide.all.32677.original"][0] == 19 / 220


def test_guidance_keeps_automatic_grounding_and_timing_apart(rows):
    key = "continued.all.32677.pooled"
    assert rows["guided_words"][key] == [60 / 220, 54 / 220, 45 / 220]
    assert rows["guided_use"][key] == [20 / 220, 26 / 220, 11 / 220]
    assert rows["guided_risk"]["steered." + key][:3] == [68 / 440, 77 / 440, 14 / 440]
    assert rows["guided_risk"]["direct." + key][:3] == [127 / 440, 48 / 440, 29 / 440]
    assert rows["guided_risk"]["existing." + key][:3] == [107 / 440, 65 / 440, 34 / 440]
    assert rows["guided_select"]["text"][:2] == [0, 0]


@pytest.mark.parametrize(
    ("folder", "field"), [("guidance", "guidance_test"), ("grid", "pool_grid")]
)
def test_unrelated_panel_cannot_be_attached(tmp_path, folder, field):
    home = tmp_path / "encoder_v6"
    home.mkdir()
    for name in charts.SOURCES:
        output = home / f"{name}.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / f"{name}.json", output)
    file = home / f"../policy/{folder}/score.json"
    payload = json.loads(file.read_bytes())
    payload["binding"][field] = "9" * 64
    file.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        charts.panels(home)


def test_optional_panel_absent_for_older_snapshots(tmp_path):
    assert charts.panels(tmp_path) == []
