from copy import deepcopy
from pathlib import Path

import pytest


@pytest.fixture
def replay(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_token_replay

    return v6_token_replay


def test_trace_proves_equivalent_codes_respects_timing_and_keeps_ids_out_of_text(replay):
    row = {"speech_id": 2, "delivery_id": 4, "tone_id": 5, "word_index": None}
    tokens = [dict(row, start_ms=i * 80, end_ms=i * 80 + 80, available_ms=i * 80 + 240) for i in range(10)]
    for token in tokens[8:]:
        token["event_id"] = 6
        token["event_scores"] = {"overlap": 0.6}
    trace = {"tokens": tokens, "words": [], "delay_ms": 160, "tick_ms": 80}
    replay.compare(trace, deepcopy(trace), "urgency=high")
    for change in ({"event_id": 255}, {"start_ms": 831}, {"available_ms": 400}, {"tone_id": 6},
                   {"event_scores": {"overlap": 0.4}}, {"word_index": 0}):
        copy = deepcopy(trace)
        copy["tokens"][8].update(change)
        with pytest.raises(ValueError):
            replay.compare(copy, trace, "urgency=high")
    for bad in ("tone_id", "event_id", "speech_id", "delivery_id"):
        with pytest.raises(ValueError):
            replay.compare(trace, trace, f"{bad}=5")


def test_rendered_word_uses_no_future_audio(replay):
    ok = {"text": "a", "start": 0, "end": 0.8, "affect": {"pool_start_ms": 0, "pool_end_ms": 800}}
    assert replay.word_stats([ok]) == 1
    for first, last in [(-1, 800), (800, 800), (500, 880), (0, 801)]:
        word = ok | {"affect": {"pool_start_ms": first, "pool_end_ms": last}}
        with pytest.raises(ValueError):
            replay.word_stats([word])
