import shutil
from pathlib import Path

import pytest

from scripts import v6_evidence_charts as charts

ROOT = Path("experiments/encoder_v6")


@pytest.fixture(scope="module")
def rows():
    sections = charts.panels(ROOT)
    assert len(sections) == len({s["id"] for s in sections}) == 18
    for section in sections:
        ids = [r["id"] for r in section["rows"]]
        assert len(set(ids)) == len(ids)
        assert section["baseline"] in ids
    return {s["id"]: {r["id"]: r["values"] for r in s["rows"]} for s in sections}


def test_test_actors_are_separate_from_clip_folds(rows):
    assert rows["cafe_role"]["guided_medium232"] == pytest.approx([0.6521, 0.7682], abs=0.0001)
    assert rows["cafe_power"]["causal42"][1] == 426 / 432
    assert rows["hide_id"]["speaker"] == pytest.approx([0.268, 0.1896, 0.8704], abs=0.0001)
    assert rows["hide_cost"]["speaker"][0] == pytest.approx(1.187649, abs=1e-6)


def test_word_and_reader_weighting(rows):
    assert rows["stress_readers"]["wide_fused"][0] == pytest.approx(0.510986)
    assert rows["stress_match"]["published"][0] == pytest.approx(0.49978654)
    assert rows["stress_match"]["wide_fused"][0] == pytest.approx(0.52532663)


def test_synthetic_listener_and_simultaneous_moves(rows):
    assert rows["style_dyads"]["small_soft"] == [214 / 342, 26 / 47]
    assert rows["style_cost"]["small"][0] == pytest.approx(4.58250)
    assert rows["request_labels"]["learned"] == [1, 54 / 96, 69 / 96]
    assert rows["request_match"]["learned"] == [19 / 96, 18 / 96, 0]
    assert rows["request_match"]["explicit"][1] == 4 / 96


def test_candidate_scores_are_distinct_from_review(rows):
    assert rows["tuned_choice"]["paired"][0] == 34 / 71
    assert rows["tuned_say"]["paired"] == [19 / 71, 16 / 71]
    assert rows["tuned_audit"]["paired"] == [27 / 110, 20 / 110, 29 / 110]
    assert rows["action_pair"]["ce"] == [9 / 48, 14 / 48, 0]
    assert rows["action_turn"]["ce"][:2] == [36 / 96, 57 / 96]


def test_worker_cold_and_later_requests(rows):
    assert rows["voice_stream"]["trial"] == pytest.approx([315.79, 481.12], abs=0.01)
    assert rows["voice_warm"]["trial"] == pytest.approx([420.75, 667.11, 423], abs=1)
    assert rows["voice_stress"]["reference"] == pytest.approx([1089.96, 1475, 864.63], abs=1)


@pytest.mark.parametrize(
    "name",
    [
        "speaker_dev",
        "cafe_predictions",
        "action_continuation_test",
        "reply_lora_large_test",
        "../synthesis/first_audio_v8/lock",
        "../reasoning/requests/predictions",
        "prominence_published_predictions",
    ],
)
def test_altered_results_cannot_be_combined(tmp_path, name):
    root = tmp_path / "model"
    root.mkdir()
    for key in charts.FILES:
        target = root / f"{key}.json"
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ROOT / f"{key}.json", target)
    with (root / f"{name}.json").open("ab") as f:
        f.write(b" ")
    with pytest.raises(ValueError, match="Different chart source"):
        charts.panels(root)
