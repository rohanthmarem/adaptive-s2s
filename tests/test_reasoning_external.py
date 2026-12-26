import io
import sys
from fractions import Fraction
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from reasoning_external import RemoteColumns, external_score, scalar
from reasoning_semantic_benchmark import (
    arm_scores,
    previous,
    semantic,
    structure_panels,
)

from inkling_duplex.reasoning import plan_reasoning


def test_structural_sets_are_unique_complete_and_include_unseen_program_families():
    panels = structure_panels()
    texts = [q for rows in panels.values() for _, q, _ in rows]
    assert len(set(texts)) == len(texts) == 88
    for name, rows in panels.items():
        result = arm_scores(rows, plan_reasoning)
        if name == "scope_controls":
            assert not result["triggered_controls"]
        else:
            assert result["pairs"] == 16 and result["answerable"] == 32
            assert not result["wrong_rows"]
    rows = panels["new_surface_forms"]
    assert arm_scores(rows, previous)["correct"] == 0
    assert arm_scores(rows, semantic)["correct"] == 14
    with pytest.raises(ValueError):
        arm_scores(rows[:-1], previous)


def test_external_evaluation_requires_a_unique_exact_numeric_answer():
    assert scalar("That's minus 5.002.") == Fraction("-5.002")
    assert scalar("That's 3 or maybe 4.") is None
    assert scalar("Yes, that comes to 7.") is None
    records = [
        ("What's four plus eight?", ["12.0"]),
        ("What time is it?", ["10"]),
        ("How many books?", ["11"]),
        ("What is 2 minus 5?", ["3"]),
        ("Is 2 more than 1?", ["2"]),
    ]
    counts = external_score(records, plan_reasoning)
    assert counts == {
        "n": 5,
        "answered": 3,
        "correct": 1,
        "clarify": 0,
        "fallback": 2,
        "wrong_or_unscored": [3, 4],
    }


def test_external_reader_rejects_full_media_downloads_or_partial_responses(monkeypatch):
    with RemoteColumns("https://example.org/test", 10) as stream:
        assert stream.seek(-4, 2) == 6
        with pytest.raises(ValueError):
            stream.read()
        with pytest.raises(ValueError):
            stream.read(1_000_001)

        def response(req, timeout):
            assert req.headers["Range"] == "bytes=6-9"
            body = io.BytesIO(b"clip")
            body.status = 200
            return body

        monkeypatch.setattr("reasoning_external.urlopen", response)
        with pytest.raises(ValueError, match="honor"):
            stream.read(4)
        assert stream.tell() == 6 and stream.downloaded == 0
