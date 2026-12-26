from copy import deepcopy
from pathlib import Path

import pytest


@pytest.fixture
def packet(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_packet_audit
    from test_note_codec import codebook, example

    book = codebook()
    sample = example(25)
    sample["focus"] = {"kind": "requested_emphasis", "available_ms": sample["audio_ms"]}
    sample["words"][0]["focus_id"] = 206
    trace = book.unpack(book.pack(sample))
    return v6_packet_audit, book, trace


def test_round_trip_checks_words_ticks_and_prefixes_without_hidden_scores(packet):
    audit, book, trace = packet
    trace["words"][1]["affect"] = {"unsupported": 1}
    trace["tokens"][-1]["event_scores"]["laugh"] = 1.
    read, result = audit.replay(book, trace)
    assert len(read["tokens"]) == result["tokens"] == 25
    assert result["words"] == 2 and result["focus"] == 1 and result["tones"] == 1
    assert result["tone_error"] == 0
    assert result["packet_bytes"] == len(book.pack(trace))
    assert result["code_bytes"] == 3 * 25 + 17 + 2
    assert "affect" not in read["words"][1]
    assert read["tokens"][-1]["event_scores"]["laugh"] < 1.


@pytest.mark.parametrize(("which", "index", "key", "value"), [
    ("tokens", 4, "speech_id", 17), ("tokens", 16, "word_index", 1),
    ("tokens", 8, "event_id", 29), ("tokens", 11, "available_ms", 1),
    ("words", 0, "text", "please"), ("words", 0, "focus_id", 207),
    ("words", 1, "tone_prefix", None),
])
def test_changes_to_recoverable_fields_fail(packet, which, index, key, value):
    audit, _, trace = packet
    change = deepcopy(trace)
    change[which][index][key] = value
    with pytest.raises(ValueError):
        audit.check(trace, change)


def test_word_prefixes_use_the_same_lag_and_vocabulary(packet):
    audit, _, trace = packet
    change = deepcopy(trace)
    prefix = change["words"][1]["tone_prefix"]
    prefix["probs"]["angry"] += 2e-7
    assert audit.check(trace, change)["tone_error"] == pytest.approx(2e-7)
    prefix["available_ms"] += 80
    with pytest.raises(ValueError):
        audit.check(trace, change)
    prefix["available_ms"] -= 80
    del prefix["probs"]["angry"]
    with pytest.raises(ValueError):
        audit.check(trace, change)
