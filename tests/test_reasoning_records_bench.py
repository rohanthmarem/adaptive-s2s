import io
import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from benchmark_reasoning_records import (
    COLD,
    LEXICAL,
    STATE,
    Scored,
    cell_outcome,
    lexical_at_coverage,
)
from reasoning_records_pairs import chosen, probes, scenarios
from reasoning_records_sources import Session, dialogues, kv_target


def example():
    return Session(
        "test",
        "self",
        "self",
        ("trail", "sign", "zone"),
        (("Valley", "Purple", "East"), ("Peak", "Orange", "North"), ("Pass", "Pink", "West")),
        (),
    )


def test_aligned_reference_requires_a_unique_requested_row_and_literal_next_reply():
    turn = {
        "dialogue_acts": {
            "binary": [{"intent": "request", "slot": "time"}, {"intent": "request", "slot": "host"}]
        }
    }
    rows = (("A", "8pm", "May"), ("B", "9pm", "May"))
    columns = ("event", "time", "host")
    assert kv_target(turn, {"utterance": "With May at 8 PM."}, columns, rows) == (
        ((0, 1), (0, 2)),
        "eligible",
    )
    assert kv_target(turn, {"utterance": "With Maya at 8 PM."}, columns, rows)[0] is None
    assert kv_target(turn, {"utterance": "With May."}, columns, rows)[0] is None
    assert kv_target(turn, {"utterance": "With May at 8 PM or 9 PM."}, columns, rows) == (
        None,
        "multiple_rows",
    )
    assert kv_target(turn, None, columns, rows) == (None, "no_response")


def test_partial_or_duplicate_records_never_get_full_credit():
    assert cell_outcome(((1, 2), (1, 1)), ((1, 1),)) == "partial"
    assert cell_outcome(((1, 2),), ((0, 2),)) == "other_row"
    assert cell_outcome(((1, 2),), ((1, 2), (1, 1))) == "other_field"
    assert cell_outcome(((1, 2),), ()) == "deferred"


def test_tie_weighted_baseline_correct_at_matched_count():
    def row(ok):
        return Scored("g", "c", "s", 1, "form", "eligible", 1, {LEXICAL: "correct" if ok else "other_row"}, 2)

    assert lexical_at_coverage([row(True), row(False)], 1) == {
        "expected_correct_random_ties": 0.5,
        "answered": 1,
    }


def test_one_selection_per_distinct_table_and_no_leak_from_row_order():
    data = example()
    selected = chosen(data)
    assert selected == chosen(data)
    variants = {
        name: (record, history, text, expected)
        for name, record, history, text, expected, _ in scenarios(selected)
    }
    assert len({variants[x][2] for x in ("base", "withheld", "ambiguous", "changed", "shuffled")}) == 1
    result = probes([data, data])
    assert result["tables"]["test"]["selected"] == 1
    assert result["complete"][STATE]["full_value_path"] == 1
    assert result["complete"][STATE]["clarify_then_resolve"] == 1
    assert result["complete"][COLD]["clarify_then_resolve"] == 0
    assert result["issues"] == []


def test_streamed_sessions_may_cross_chunks_and_cannot_end_in_a_partial_item():
    examples = [{"value": "a" * 40000}, {"value": "b" * 50000}]
    encoded = json.dumps(examples).encode()
    assert list(dialogues(io.BytesIO(encoded))) == examples
    with pytest.raises(ValueError):
        list(dialogues(io.BytesIO(encoded[:-12])))
