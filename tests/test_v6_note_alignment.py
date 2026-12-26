from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from adaptive_s2s.types import Transcript, Word


@pytest.fixture
def alignment(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_note_alignment
    return v6_note_alignment


def test_lexical_alignment_does_not_assume_years_phone_numbers_or_decimal_readings(alignment):
    assert alignment.lexical("8,000!") == ["eight", "thousand"]
    assert alignment.lexical("27.") == ["twenty", "seven"]
    assert alignment.lexical("I’m") == ["i'm"]
    assert alignment.lexical("Re-entry.") == ["re", "entry"]
    for unknown in ["07", "A22", "19.8", "9:05", "1993", "-12", "9%", "$2", "1/4", "0.5", "!", "300000000000"]:
        assert alignment.lexical(unknown) == []


def test_refinement_keeps_raw_surface_order_and_probabilities(alignment):
    source = Transcript("Need 8,000, now!", [Word("Need", .1, .3, .9), Word("8,000,", .3, .8, .8),
                                               Word("now!", .8, 1., .7)], model="test")
    before = repr(source)

    def refine(_, normalized):
        assert [w.text for w in normalized.words] == ["need", "eight", "thousand", "now"]
        return replace(normalized, words=[replace(w, start=i * .2, end=i * .2 + .15)
                                          for i, w in enumerate(normalized.words)])

    result = alignment.align(np.zeros(16000), source, refine=refine)
    assert repr(source) == before
    assert result.text == source.text and result.model == "test"
    assert [w.text for w in result.words] == ["Need", "8,000,", "now!"]
    assert [w.prob for w in result.words] == [.9, .8, .7]
    assert result.words[1].start == .2 and result.words[1].end == .55

    class Scores:
        def attach(self, trace, hidden):
            assert [r["text"] for r in trace["words"]] == ["need", "eightthousand", "now"]
            for row, score in zip(trace["words"], [91, 220, 4], strict=True):
                row["focus_id"] = score
            trace["focus"] = {"available_ms": 1000}

    trace = {"words": [vars(w).copy() for w in result.words]}
    alignment.PronouncedFocus(Scores()).attach(trace, None)
    assert trace["words"][1] == {**vars(result.words[1]), "focus_id": 220}
    assert trace["focus"] == {"available_ms": 1000}


def test_empty_outlying_unsupported_and_failed_alignment_keep_word_identity(alignment):
    wave = np.zeros(16000)
    for source in [Transcript("", []), Transcript("zero", [Word("zero", 2, 3)]),
                   Transcript("At 9:05", [Word("At", 0, .1), Word("9:05", .2, .3)])]:
        assert alignment.align(wave, source, refine=lambda *_: pytest.fail("Unsafe to realign")) is source
    source = Transcript("So so", [Word("So", 0, .2), Word("so", .2, .5)])
    assert alignment.align(wave, source, refine=lambda _, text: text) is source
    with pytest.raises(ValueError, match="identity"):
        alignment.align(wave, source, refine=lambda _, t: replace(t, words=[Word("no", 0, .4)]))
    with pytest.raises(ValueError, match="interval"):
        alignment.align(wave, source, refine=lambda _, t: replace(t, words=[Word("so", .5, .8), Word("so", .1, .4)]))


def test_bad_clock_only_disables_its_own_part_of_a_long_recording(alignment):
    words = [Word("At", 0, .1), Word("9:05", .2, .3), Word("Take", 20, 20.1), Word("two", 20.1, 20.2)]
    source = Transcript("At 9:05. Take two.", words)
    seen = []

    def refine(wave, text):
        seen.append(([w.text for w in text.words], len(wave)))
        assert min(w.start for w in text.words) >= 0 and max(w.end for w in text.words) <= len(wave) / 16000
        return replace(text, words=[replace(w, start=w.start + .01) for w in text.words])

    result = alignment.align(np.zeros(22 * 16000), source, refine=refine)
    assert len(seen) == 1 and seen[0][0] == ["take", "two"] and seen[0][1] <= 16000
    assert result.words[:2] == source.words[:2]
    assert result.words[-1].start == pytest.approx(20.11)
    assert alignment.lexical(".5") == []
