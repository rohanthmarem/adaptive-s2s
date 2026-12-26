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


def test_prefix_probabilities_are_derived_only_from_available_bytes(replay):
    import torch

    from adaptive_s2s.causal_prosody import AFFECT_LABELS

    table = torch.eye(256, 8)
    ids = [4, 1, 7, 2, 4]
    scores = table[ids[:3]].mean(0).softmax(0)
    prefix = {"count": 3, "target_end_ms": 240, "available_ms": 400,
              "probs": dict(zip(AFFECT_LABELS, scores.tolist(), strict=True))}
    word = {"start": 0.2, "end": 0.41, "tone_prefix": prefix}
    tokens = [dict(tone_id=k, available_ms=240+i*80) for i, k in enumerate(ids)]
    assert replay.verify_decoder([word], tokens, table) == 1
    for change in ({"count": 4}, {"target_end_ms": 320}, {"available_ms": 480},
                   {"probs": dict.fromkeys(AFFECT_LABELS, 0.125)}):
        with pytest.raises(ValueError):
            replay.verify_decoder([word | {"tone_prefix": prefix | change}], tokens, table)
