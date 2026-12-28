from types import SimpleNamespace

import numpy as np
import pytest
import torch

from adaptive_s2s import fused_listener as live
from adaptive_s2s.affect_runtime import AffectStream
from adaptive_s2s.causal_frontend import CausalSpeechStem
from adaptive_s2s.chunk_acoustics import WaveContext
from adaptive_s2s.chunk_teacher import Geometry, OfflineContext, convert, merge
from adaptive_s2s.listener_reference import ReferenceHead, pool
from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect
from inkling_duplex.turn_encoder import TurnEncoder


@pytest.fixture
def model():
    torch.manual_seed(3401)
    geom = Geometry(width=24, heads=3, prefix=2, history=3, groups=4, kernel=5, rank=4)
    wave = WaveContext(CausalSpeechStem(), merge(convert(OfflineContext(geom))))
    anchor = StreamingAffect(EncoderConfig(width=16, layers=2))
    return live.FusedListener(anchor, wave)


def samples(count, seed=3304):
    return np.random.default_rng(seed).normal(0, 0.06, count * 1280).astype(np.float32)


def test_ticks_and_unequal_rate_pooling_reproduce_the_batch_model(model):
    x = samples(9)
    turn = model.stream()
    with pytest.raises(ValueError):
        turn.vector()
    turn.push(x[:1280])
    turn.push(x[1280:6400])
    seen = turn.bridge_ticks().hidden.clone()
    turn.push(x[6400:])
    joined = turn.bridge_ticks()
    torch.testing.assert_close(seen, joined.hidden[:5], atol=0, rtol=0)
    assert joined.hidden.shape == (9, 40)
    baseline = AffectStream(SimpleNamespace(model=model.anchor, stem=None))
    baseline.push(x)
    original = baseline.bridge_ticks()
    with torch.inference_mode():
        frames = model.wave(torch.from_numpy(x)[None])[0]
    torch.testing.assert_close(joined.hidden[:, :16], original.hidden, atol=0.00005, rtol=0)
    torch.testing.assert_close(
        joined.hidden[:, 16:], frames.reshape(9, 4, 24).mean(1), atol=0.00005, rtol=0
    )
    torch.testing.assert_close(joined.quality, original.quality)
    torch.testing.assert_close(joined.energy, original.energy)
    expected = np.r_[
        pool(original.hidden.numpy(), np.array([9]))[0], pool(frames.numpy(), np.array([36]))[0]
    ]
    np.testing.assert_allclose(turn.vector(), expected, atol=0.00005, rtol=0)
    assert not joined.hidden.requires_grad


def test_turn_capture_reuses_features_only_for_the_exact_audio_and_words(model):
    x = samples(5)[:-67]
    turns = TurnEncoder(model)

    class Decoder:
        def begin(self):
            return SimpleNamespace(
                push=lambda a: None,
                finish=lambda: SimpleNamespace(status="ok", speech=SimpleNamespace(text="check")),
                cancel=lambda: None,
            )

        def close(self):
            pass

    decoder = turns.attach(Decoder())
    first = decoder.begin()
    first.push(x[:1023])
    first.push(x[1023:])
    first.finish()
    stream, kind = turns.take(x, "check")
    assert kind == "stream"
    replay, source = turns.take(x, "check")
    assert source == "replay"
    np.testing.assert_array_equal(replay.vector(), stream.vector())
    other = decoder.begin()
    other.push(x)
    other.finish()
    assert turns.take(x, "changed")[1] == "replay"
    aborted = decoder.begin()
    aborted.push(x)
    aborted.cancel()
    assert turns.take(x, "check")[1] == "replay"
    decoder.close()


def test_history_is_local_bounded_and_only_changes_after_a_completed_turn(model):
    mean = np.linspace(-2, 2, 80, dtype=np.float32)
    head = ReferenceHead(80, 12, 0, True).eval()
    runner = live.Readout(head, mean, np.full(80, 0.5, np.float32), 1.6)
    speaker = live.ListenerSession(model, [runner])
    history = []
    for seed in range(11):
        turn = model.stream()
        turn.push(samples(1, seed))
        vector = turn.vector()
        z = np.clip((vector - mean) / 0.5, -6, 6)
        old = (
            np.zeros_like(z)
            if not history
            else np.sum(history[-8:], axis=0) / (min(len(history), 8) + 2)
        )
        with torch.inference_mode():
            target = head(torch.from_numpy(z[None]), torch.from_numpy(old[None])) * 1.6
        observed = speaker.score(turn)
        torch.testing.assert_close(observed, target)
        torch.testing.assert_close(speaker.score(turn), observed, atol=0, rtol=0)
        torch.testing.assert_close(speaker.commit(turn), target)
        history.append(z)
        with pytest.raises(ValueError):
            speaker.commit(turn)
        with pytest.raises(ValueError):
            turn.push(samples(1))
    probe = model.stream()
    probe.push(samples(1, 4))
    fresh = live.ListenerSession(model, [runner])
    assert not torch.allclose(speaker.score(probe), fresh.score(probe))
    speaker.reset()
    torch.testing.assert_close(speaker.score(probe), fresh.score(probe))


def test_ingestion_fails_closed_before_changing_any_state(model):
    stream = model.stream()
    for invalid in (
        samples(1)[:-1],
        samples(0),
        samples(1).astype(float),
        samples(1)[None],
        np.full(1280, np.nan, np.float32),
    ):
        with pytest.raises(ValueError):
            stream.push(invalid)
    stream.push(samples(1))
    clean = model.stream()
    clean.push(samples(1))
    np.testing.assert_array_equal(clean.vector(), stream.vector())


@pytest.mark.parametrize("bad", ["mean", "std", "temperature", "shape", "head"])
def test_reject_unusable_heads(model, bad):
    size = 81 if bad == "shape" else 80
    mean = np.full(size, np.inf if bad == "mean" else 0, np.float32)
    std = np.full(size, 0 if bad == "std" else 1, np.float32)
    with pytest.raises(ValueError):
        r = live.Readout(
            ReferenceHead(size, 12, 0, bad != "head"),
            mean,
            std,
            np.nan if bad == "temperature" else 1,
        )
        live.ListenerSession(model, [r])
