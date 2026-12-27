from pathlib import Path

import pytest

pytestmark = pytest.mark.usefixtures("imports")


@pytest.fixture
def imports(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


def phrase(start=1.0, speaker="A", filler=True):
    tokens = [
        "what",
        "about",
        "um" if filler else "the",
        "timing",
        "of",
        "each",
        "of",
        "these",
        "points",
    ]
    return [
        (start + i * 0.4, start + (i + 1) * 0.4, "word", speaker, w)
        for i, w in enumerate(tokens)
    ]


def test_pairing_requires_isolated_words_on_the_same_channel():
    from v6_pause_pairs import select

    events = phrase() + phrase(6.0, "B", False)
    assert select(events) == []
    events += phrase(11.0, "A", False)
    items = select(events)
    assert len(items) == 1
    positive, ordinary = items[0]
    assert positive["speaker"] == ordinary["speaker"] == "A"
    assert positive["filler"] == pytest.approx([1.8, 2.2])
    assert ordinary["filler"] is None and ordinary["start"] == 11
    assert select(sorted(events + [(2.0, 2.1, "word", "B", "yes")])) == []


def test_hesitations_at_the_edge_repeats_and_truncated_spans_are_excluded():
    from v6_pause_pairs import select

    target = phrase()
    control = phrase(6, filler=False)
    for location in (0, 2, 7):
        current = target.copy()
        current[location] = (*target[location][:2], "unknown", "A", "uh")
        assert select(current + control) == []
    for location in (0, 1, 7, 8):
        current = phrase(filler=False)
        current[location] = (*current[location][:4], "uh")
        assert select(current + control) == []
    repeated = target.copy()
    repeated[4] = (*repeated[4][:4], "erm")
    assert select(repeated + control) == []
    shortened = target.copy()
    shortened[2] = (1.8, 1.93, "word", "A", "um")
    assert select(shortened + control) == []
    assert select(target + phrase(6) + phrase(12, filler=False)) == select(
        target + phrase(12, filler=False)
    )


def test_measured_marks_are_shifted_back_to_the_source_clock():
    from v6_pause_pairs import tally

    clips = [{"id": "a", "filler": [800, 1240]}, {"id": "b", "filler": None}]
    runs = [
        {
            "id": "a",
            "arm": "events",
            "delivered_ms": [804, 1200, 1240],
            "event_cues": 1,
            "event_prompts": 1,
        },
        {
            "id": "b",
            "arm": "events",
            "delivered_ms": [680],
            "event_cues": 0,
            "event_prompts": 0,
        },
    ]
    assert tally(clips, runs) == {
        "targets": 1,
        "detected": 1,
        "ordinary": 1,
        "ordinary_fires": 1,
        "extra_alerts": 3,
        "event_cues": 1,
        "event_prompts": 1,
    }
    with pytest.raises(ValueError):
        tally(clips, runs[:-1])
    with pytest.raises(ValueError):
        tally(clips, runs + runs[:1])


def test_within_turn_windows_do_not_overlap_or_admit_neighboring_words():
    from v6_pause_pairs import select

    words = phrase() + phrase(4.6, filler=False) + phrase(8.2, filler=False)
    positive, plain = select(words, allow_cuts=True)[0]
    assert positive["start"] == 1
    assert positive["filler"] == pytest.approx([1.8, 2.2])
    assert positive["end"] + 0.32 <= plain["start"]
    assert positive["right_pad"] == 0 and plain["left_pad"] == 0
    assert plain["filler"] is None
    intrusion = (1.6, 2.3, "word", "B", "yes")
    assert select(sorted([*words, intrusion]), allow_cuts=True) == []
