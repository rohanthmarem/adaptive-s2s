import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from benchmark_reasoning_lookup import ACTIVE, BROAD, SHUFFLE, Catalog, call, score
from reasoning_dialogue_sources import MODES, SpeechTurn, interval, turns
from reasoning_lookup_pairs import pair, select


def test_transcripts_and_hypotheses_are_separate_and_no_cumulative_requests():
    log = {
        "turns": [
            {
                "turn-index": 0,
                "output": {"transcript": "Hello"},
                "input": {"live": {"asr-hyps": [{"asr-hyp": x} for x in ("uh", "hi", "you", "they")]}},
            }
        ]
    }
    labels = {
        "turns": [
            {
                "turn-index": 0,
                "transcription": "hey",
                "requested-slots": ["phone"],
                "semantics": {"json": []},
                "goal-labels": {},
            }
        ]
    }
    (t,) = turns(log, labels)
    assert t.manual == "hey" and not t.requested and t.prompt == "Hello" and t.response == ""
    assert t.hypotheses(MODES[0]) == ("hey", ())
    assert t.hypotheses(MODES[1]) == ("uh", ())
    assert t.hypotheses(MODES[2]) == ("uh", ("hi", "you"))
    with pytest.raises(ValueError):
        tuple(turns(log, {"turns": []}))


@pytest.fixture
def catalog():
    return Catalog(
        [
            {"name": "Oak", "area": "North", "addr": "12 Pine Lane"},
            {"name": "Birch", "area": "North", "addr": "27 Elm Street"},
        ]
    )


def example(response, field="addr"):
    return SpeechTurn("I can suggest Oak.", "Can I get the address?", (), frozenset([field]), {}, response)


def test_secondary_labels_require_distinct_source_alignment(catalog):
    assert catalog.named("Where is the Oak?") == 0
    assert catalog.named("Try Oakwood or the birches.") is None
    assert catalog.named("Try Oak and Birch.") is None
    assert catalog.reference(example("12 Pine Lane.")) == 0
    assert catalog.reference(example("12 Pine Lanes.")) is None
    assert catalog.reference(example("Birch is on 12 Pine Lane.")) is None
    assert catalog.reference(example("Oak or Birch is on 12 Pine Lane.")) is None
    assert catalog.reference(example("North.", "area")) is None
    assert catalog.reference(example("Birch is in the North.", "area")) == 1


def test_missing_or_wrong_anchor_cannot_get_grounding_credit(catalog):
    t = example("On 12 Pine Lane.")
    for arm in (ACTIVE, SHUFFLE):
        p = call(arm, catalog, 0, t.prompt, t.manual, ())
        assert score(p, t.requested, catalog.reference(t)) == (
            "verified" if arm == ACTIVE else "wrong_row",
            True,
        )
        assert score(p, frozenset(), None) == ("no_request", False)
        assert score(p, frozenset(["addr", "phone"]), None) == ("partial", False)
    sample = select(catalog, [t])
    assert pair(ACTIVE, sample)["both"] == 1
    assert pair(ACTIVE, sample)["clarify_resolved"] == 1
    assert not pair(BROAD, sample)["withhold_value_answer"]


def test_pairing_bootstraps_whole_calls():
    assert interval([(1, 0), (3, 0)]) == [0.0, 0.0]
    assert interval([(1, 1), (2, -2)]) == [-100.0, 100.0]
    assert interval([]) is None
