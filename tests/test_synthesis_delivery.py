import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from benchmark_synthesis_delivery import StudyFiles, development_plan, holdout_plan, locked_choice
from check_synthesis_contour import waveform
from evaluate_synthesis_delivery import align, new_edits


def test_development_only_uses_previous_cases_in_both_directions():
    items = list(development_plan())
    assert len(items) == 112 * 5
    assert len({r["key"] for r in items}) == 112
    for start in range(0, len(items), 5):
        group = items[start:start + 5]
        assert len({r["key"] for r in group}) == 1
        assert not group[0]["key"].startswith("new-")
        assert {r["arm"] for r in group} == {"fixed", "light_h", "light_u", "moderate_h", "moderate_u"}


def test_holdout_uses_each_unchanged_speed_and_includes_the_previous_profile():
    items = list(holdout_plan())
    assert len(items) == len({(r["key"], r["arm"]) for r in items}) == 96 * 9
    for start in range(0, len(items), 9):
        group = items[start:start + 9]
        assert len({r["text"] for r in group}) == len({r["voice"] for r in group}) == 1
        assert group[0]["arm"] == "fixed"
        assert {r["arm"] for r in group} == {
            "fixed", "old_h", "old_u", "hold_h", "hold_u", "speed_h", "speed_u", "both_h", "both_u",
        }


def test_incomplete_or_modified_selection_data_must_not_reach_holdout(tmp_path):
    folder = tmp_path / "development"
    folder.mkdir()
    with pytest.raises(FileNotFoundError):
        locked_choice(tmp_path)
    (folder / "summary.json").write_text(json.dumps({"profile": "light", "table_sha256": "wrong"}))
    (folder / "observations.csv").write_text("different")
    with pytest.raises(ValueError, match="changed"):
        locked_choice(tmp_path)


def test_resume_refuses_mismatched_audio_or_experiment(tmp_path):
    experiment = StudyFiles(tmp_path, {"step": "one"})
    case = dict(key="item", text="I can check.", arm="fixed")
    samples = np.linspace(-0.1, 0.1, 3000, dtype=np.float32)
    assert not experiment.has(case)
    experiment.save(case, samples)
    fresh = StudyFiles(tmp_path, {"step": "one"})
    assert fresh.has(case)
    with pytest.raises(ValueError, match="stale"):
        fresh.has(case | {"text": "Something else."})
    with pytest.raises(ValueError, match="configuration"):
        StudyFiles(tmp_path, {"step": "new"})
    record = json.loads((tmp_path / "contour/renders.jsonl").read_text())
    np.testing.assert_array_equal(waveform(tmp_path, record), samples)
    (tmp_path / "contour" / record["file"]).unlink()
    with pytest.raises(ValueError, match="stale"):
        fresh.has(case)


def test_new_errors_count_distinct_missed_words_even_at_equal_total_wer():
    text = "Do you want fifteen or fifty?"
    assert new_edits(text, "Do you want fifteen or fifty?", "Do you want 15 or 50?") == 0
    assert new_edits(text, text, "You want 15 or fifty?") == 1
    assert new_edits(text, "Do you want 50 or 50?", "Do you want 15 or 15?") == 1
    assert new_edits(text, "You want 15 or fifty?", text) == 0
    assert new_edits(text, text, "Do you want fifteen or or fifty?") == 1


def test_secondary_decodes_include_both_lost_and_recovered_words_but_exclude_format_changes():
    from check_synthesis_words import disagreements

    text = "Would you like fifteen?"
    rows = [
        dict(key="case", text=text, arm=a, reference=r, whisper_transcript=s)
        for a, r, s in (
            ("fixed", "fixed", text), ("hold_h", "fixed", "Would you like 15?"),
            ("hold_u", "fixed", "You like 15?"), ("speed_h", "speed_h", "Would you 15?"),
            ("both_h", "speed_h", text),
        )
    ]
    assert [r["arm"] for r in disagreements(rows)] == ["hold_u", "both_h"]


@pytest.mark.parametrize("field", ["text", "voice", "input_sha256", "raw_samples", "engine_speed"])
def test_paired_measurement_rejects_mismatched_conditions(field):
    base = dict(key="a", text="Check it.", voice="af_kore", input_sha256={"speed": "1"}, raw_samples=12000,
                engine_speed=1.0)
    align(base, base)
    with pytest.raises(ValueError, match="mismatched"):
        align(base, base | {field: "wrong"})
