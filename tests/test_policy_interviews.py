import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from benchmark_policy_check_interviews import parse, read_archives, role


def sample(text, start=1.0, end=2.0, who="ATL_int_01"):
    return parse("ATL_se0_ag1_f_01_1", ["3", who, str(start), text, str(end)])


def test_interview_words_and_frame_bounds_are_identical_across_reference_labels():
    plain, marked = sample("It’s fine."), sample("It's fine?")
    assert plain["target"] == 0 and marked["target"] == 1
    assert marked | {"target": 0} == plain
    assert plain["text"] == "it's fine"
    assert plain["role"] == "interviewer"
    main = sample("Fine?", start=0.015, end=0.727, who="ATL_se0_ag1_f_01")
    assert main["role"] == "participant" and (main["start"], main["end"]) == (1, 36)
    assert role("ATL_se0_ag1_f_01_2", "ATL_se0_ag1_f_01") == "participant"


def test_interview_excludes_overlap_redactions_notes_and_ambiguous_questions(tmp_path):
    for text in (
        "[Really?]",
        "[Oh] yes?",
        "/??/ yes.",
        "Yes <laugh>?",
        "Yes (loud)?",
        "Why? Fine.",
        "OK",
        "?",
    ):
        assert sample(text) is None
    assert sample("Why?", who="unidentified") is None
    assert sample("Why?", end=1.2) is None
    assert sample("Why?", end=6.5) is None
    (tmp_path / "ATL_textfiles_2020.05.tar.gz").write_bytes(b"wrong data")
    with pytest.raises(ValueError, match="Wrong transcription"):
        list(read_archives(tmp_path, ["unused"]))
