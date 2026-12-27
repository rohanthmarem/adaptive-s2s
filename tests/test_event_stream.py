import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from adaptive_s2s.acoustic_tokens import LOCAL_EVENTS, AcousticUnits, LocalEvents
from adaptive_s2s.affect_runtime import AffectRuntime
from adaptive_s2s.causal_prosody import extract_causal_frames
from adaptive_s2s.continuous_events import CueHead, blocked_encode
from adaptive_s2s.delivery_model import SAMPLES
from adaptive_s2s.event_stream import EventProfile, EventStream, delivery_hint, emitted
from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect
from inkling_duplex.engine import Settings
from scripts.v6_cache import digest


def fixture():
    with torch.random.fork_rng():
        torch.manual_seed(72)
        model = StreamingAffect(EncoderConfig(width=32, layers=2, pool_width=24))
        units = AcousticUnits(torch.eye(32), torch.zeros(32), lag=2)
        units.encoder_sha = "test"
        data = {
            "encoder": "test",
            "lag": 2,
            "events": LOCAL_EVENTS,
            "burn_in": 3,
            "weight": torch.randn(5, 32),
            "bias": torch.randn(5),
            "vocabulary": {
                "centers": torch.ones(256, 5),
                "scale": torch.ones(5),
                "values": torch.zeros(256, 5),
            },
        }
        units.events = LocalEvents(data, "test", units)
        runtime = AffectRuntime(model, units=units)
        return runtime, EventProfile(
            CueHead(32, "temporal").eval(), "test", (None, 0.98)
        )


def wave(n):
    return np.random.default_rng(22).normal(0, 0.09, SAMPLES * n).astype(np.float32)


@pytest.mark.parametrize("batch", [1, 17, 32, 45, 97])
@torch.inference_mode()
def test_word_aligned_events_keep_original_backbone_and_correct_lag(batch):
    runtime, profile = fixture()
    x = wave(97)
    words = [("uh", 0, 0.48), ("wait", 0.6, 1.32), ("okay", 2.5, 4)]
    stream = EventStream(runtime, profile)
    base = runtime.stream()
    for i in range(0, len(x), batch * SAMPLES):
        block = x[i : i + batch * SAMPLES]
        base.push(block)
        stream.push(block)
    for a, b in zip(base.bridge_ticks(), stream.bridge_ticks(), strict=True):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)
    original = base.align(words)
    trace = stream.align(words)
    assert len(trace["tokens"]) == 95
    frames = torch.from_numpy(extract_causal_frames(x)[0])
    ref = profile.head(blocked_encode(runtime.model, frames)[None])[0, 2:].sigmoid()
    for i, (before, after) in enumerate(
        zip(original["tokens"], trace["tokens"], strict=True)
    ):
        for k in (
            "start_ms",
            "end_ms",
            "available_ms",
            "speech_id",
            "delivery_id",
            "word_index",
        ):
            assert before[k] == after[k]
        if i < 3:
            assert "event_scores" not in after
            continue
        assert [after["event_scores"][k] for k in LOCAL_EVENTS[:2]] == pytest.approx(
            ref[i].tolist(), abs=2e-5
        )
        for cue in LOCAL_EVENTS[2:]:
            assert before["event_scores"][cue] == after["event_scores"][cue]
        assert 0 <= after["event_id"] < 256
    assert trace["words"][0]["event_peaks"]["filled_pause"] == pytest.approx(
        float(ref[3:6, 1].max()), abs=2e-5
    )
    assert stream.complete(x) is stream
    truncated = stream.complete(x[: 9 * SAMPLES])
    assert truncated is not stream and truncated.profile is profile
    assert (
        truncated.align(words)["tokens"]
        == EventStream(runtime, profile)
        .complete(x[: 9 * SAMPLES])
        .align(words)["tokens"]
    )


def test_short_and_stale_audio_cannot_carry_a_prior_alert():
    runtime, profile = fixture()
    stream = EventStream(runtime, profile, recent=True)
    assert stream.align([]) is None
    stream.push(wave(2))
    assert stream.align([])["alerts"] == []
    assert stream.complete(-wave(2)).recent
    assert stream.align([])["tokens"] == []
    with pytest.raises(ValueError):
        stream.push(np.zeros(55, dtype=np.float32))
    with pytest.raises(ValueError):
        EventStream(runtime, EventProfile(profile.head, "other", profile.cuts))


def test_proof_of_two_ticks_is_required_even_before_a_prefix_is_revised():
    scores = torch.tensor(
        [[1.0, 0.99], [1.0, 0.7], [1.0, 0.999], [1.0, 0.99], [1.0, 0.998]]
    )
    tokens = [
        {
            "word_index": 1,
            "start_ms": 80 * i,
            "end_ms": 80 * (i + 1),
            "available_ms": 80 * (i + 3),
        }
        for i in range(5)
    ]
    assert emitted(tokens[:3], scores[:3], (None, 0.98)) == []
    rows = emitted(tokens, scores, (None, 0.98))
    assert len(rows) == 1
    assert rows[0]["event"] == "filled_pause" and rows[0]["word_index"] == 1
    assert (
        rows[0]["start_ms"] == 160
        and rows[0]["end_ms"] == 320
        and rows[0]["available_ms"] == 480
    )
    span = SimpleNamespace(word_start=1, word_end=2, evidence="good")
    trace = {"words": [{"text": "I"}, {"text": " um"}], "alerts": rows}
    turn = SimpleNamespace(
        formatted="base",
        transcript="I um",
        acoustic_units=trace,
        spans=[span],
        evidence="good",
    )
    assert delivery_hint(turn) == "heard=filled_pause@w2"
    span.evidence = "missing"
    assert delivery_hint(turn) == ""
    span.evidence = "good"
    turn.transcript = "something else"
    assert delivery_hint(turn) == ""
    assert Settings().delivery(turn, None, 0) == "base"


def test_scores_are_validated_even_on_very_short_recordings():
    runtime, _ = fixture()
    for malformed in [
        torch.empty(0, 1),
        torch.zeros(5, 2),
        torch.ones(2, 2) * 1.1,
        torch.full((2, 2), float("nan")),
    ]:
        with pytest.raises(ValueError):
            runtime.units.timeline(torch.ones(4, 32), [], cue_scores=malformed)


def test_binding_rejects_replaced_weights_or_unrelated_encoder(tmp_path):
    runtime, profile = fixture()
    graph = tmp_path / "ticks.onnx"
    readout = tmp_path / "readout.pt"
    weights = tmp_path / "small_temporal.pt"
    path = tmp_path / "event_head.json"
    graph.write_bytes(b"g")
    readout.write_bytes(b"r")
    config = {"width": 32, "name": "temporal"}
    torch.save(
        {
            "state": profile.head.state_dict(),
            "config": config,
            "meta": {"lag": 2, "arm": "small_temporal"},
        },
        weights,
    )
    record = EventProfile.record(tmp_path, weights, profile.cuts)
    path.write_text(json.dumps(record))
    options = {
        "event_head": str(path),
        "affect_encoder": str(tmp_path),
        "recent_affect": True,
    }
    settings = Settings(**options)
    assert settings.needs_affect_stream
    runtime.units.encoder_sha = digest(graph)
    stream = settings.affect_stream(runtime)
    assert stream.profile.cuts == profile.cuts and stream.recent
    with pytest.raises(ValueError):
        Settings(event_head=str(path))
    with pytest.raises(ValueError):
        Settings(**{**options, "recent_affect": False}, segmented_affect=True)
    for f in [graph, readout, weights]:
        b = f.read_bytes()
        f.write_bytes(b"x")
        with pytest.raises(ValueError):
            Settings(**options)
        f.write_bytes(b)


@pytest.mark.parametrize("chunk", [1, 9, 41, 110])
@torch.inference_mode()
def test_voice_note_shares_the_bounded_trajectory_without_dropping_metadata(chunk):
    from adaptive_s2s.types import Transcript, Word
    from scripts.v6_event_note import encode_note

    runtime, profile = fixture()
    x = wave(108)
    text = Transcript("okay", [Word("okay", 0.44, 0.97, 0.973)])
    trace = encode_note(x[:-9], runtime, profile, text, chunk)
    assert trace["uncovered_tail_ms"] == pytest.approx(240 - 9000 / 16000)
    assert trace["words"][0]["prob"] == 0.973
    assert trace["context"]["stride_ms"] == 2560
    assert len(trace["tokens"]) == 105
    live = EventStream(runtime, profile).complete(x[:-9]).align([("okay", 0.44, 0.97)])
    assert live["alerts"] == trace["alerts"]
    for row, expected in zip(trace["tokens"][3:], live["tokens"][3:], strict=True):
        for label in ["laugh", "filled_pause"]:
            assert row["event_scores"][label] == pytest.approx(
                expected["event_scores"][label], abs=2e-5
            )
    with pytest.raises(ValueError):
        encode_note(x, runtime, profile, text, 0)


def test_empty_voice_note_keeps_uncovered_end_and_recognized_word():
    from adaptive_s2s.types import Transcript, Word
    from scripts.v6_event_note import encode_note

    runtime, profile = fixture()
    trace = encode_note(
        wave(1)[:40], runtime, profile, Transcript("a", [Word("a", 0, 0.002)])
    )
    assert trace["uncovered_tail_ms"] == 2.5
    assert trace["text"] == "a"
    assert trace["alerts"] == trace["tokens"] == []


def test_filtered_disfluencies_use_their_time_without_claiming_a_word():
    spans = [SimpleNamespace(word_start=i, word_end=i, evidence="good") for i in (1, 2)]
    trace = {
        "words": [
            {"text": "my", "start": 0.0, "end": 0.28},
            {"text": "name", "start": 0.69, "end": 1.12},
        ],
        "alerts": [
            {
                "event": "filled_pause",
                "word_index": 1,
                "start_ms": 560,
                "end_ms": 720,
                "available_ms": 880,
            }
        ],
    }
    turn = SimpleNamespace(
        transcript="my name", acoustic_units=trace, spans=spans, evidence="good"
    )
    assert delivery_hint(turn) == "heard=filled_pause@640ms"
    trace["alerts"] = [
        {
            "event": "filled_pause",
            "word_index": None,
            "start_ms": 320,
            "end_ms": 480,
            "available_ms": 640,
        }
    ]
    assert delivery_hint(turn) == "heard=filled_pause@400ms"
    for span in spans:
        span.evidence = "missing"
        assert delivery_hint(turn) == ""
        span.evidence = "good"
    trace["words"][1].update(start=3.2, end=3.6)
    assert delivery_hint(turn) == ""
    trace["alerts"][0].update(word_index=0, event="laugh")
    assert delivery_hint(turn) == "heard=laugh@400ms"


@pytest.mark.parametrize("word", ["Um,", "uhm", "Uh", "Err...", "erm"])
def test_delivery_uses_word_position_for_explicit_filler(word):
    span = SimpleNamespace(word_start=1, word_end=1, evidence="good")
    trace = {
        "words": [{"text": word}],
        "alerts": [
            {"event": "filled_pause", "word_index": 0, "start_ms": 0, "end_ms": 160}
        ],
    }
    turn = SimpleNamespace(
        transcript=word, spans=[span], acoustic_units=trace, evidence="good"
    )
    assert delivery_hint(turn) == "heard=filled_pause@w1"
