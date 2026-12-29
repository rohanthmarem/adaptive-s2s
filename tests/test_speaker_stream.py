import numpy as np
import pytest
import torch

from adaptive_s2s import speaker_stream as live
from adaptive_s2s.causal_frontend import CausalSpeechStem
from adaptive_s2s.causal_prosody import extract_causal_frames
from adaptive_s2s.chunk_acoustics import WaveContext
from adaptive_s2s.chunk_teacher import Geometry, OfflineContext, convert, merge
from adaptive_s2s.innovation import ChangeConfig, ChangePath, DualScale
from adaptive_s2s.listener_reference import pool
from adaptive_s2s.speaker_views import SpeakerViews, fit_projection, project
from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect
from inkling_duplex.listener_slots import center


def samples(count, seed=3304):
    return np.random.default_rng(seed).normal(0, 0.06, count * 1280).astype(np.float32)


def stack(wide=True, power=0.25):
    torch.manual_seed(3304)
    geom = Geometry(width=24, heads=3, prefix=2, history=3, groups=4, kernel=5, rank=4)
    wave = WaveContext(CausalSpeechStem(), merge(convert(OfflineContext(geom))))
    first = StreamingAffect(EncoderConfig(width=16, layers=2))
    names = ["small", "small", "early", "middle", "final"]
    if wide:
        cfg = ChangeConfig(
            width=16, heads=4, layers=1, taps=(1, 2, 3), tapped_width=24, projection=8
        )
        second = StreamingAffect(EncoderConfig(width=24, layers=3))
        first = DualScale(first, second, ChangePath(cfg), True)
        names[1] = "wide_delta"
    rng = np.random.default_rng(728)
    axes = {}
    for name in dict.fromkeys(names):
        rows = rng.normal(size=(20, 32 if name in ("small", "wide_delta") else 48)).astype(
            np.float32
        )
        axes[name] = fit_projection(rows, np.ones(20, bool), 8)
    heads = [(SpeakerViews(8, 16, 24, 0.3, 0.15), a) for a in (0.5, 1.0, 1.25)]
    reader = live.SpeakerReadout(names, axes, power, heads)
    return live.SpeakerStream(first, wave, reader)


@torch.inference_mode()
def batch(model, x):
    frames, extra, _ = extract_causal_frames(x)
    encoded, _ = model.anchor.encode(torch.from_numpy(frames)[None])
    hidden = encoded[0].numpy()
    inputs, _ = model.wave.stem.features(torch.from_numpy(x)[None])
    acoustic = model.wave.context(inputs)
    raw = {"small": hidden[:, :16], "wide_delta": hidden[:, 16:]}
    raw.update(
        {k: t[0].numpy() for k, t in zip(("early", "middle", "final"), acoustic, strict=True)}
    )
    reader = model.reader
    vectors = []
    for name in reader.names:
        states = raw[name]
        p = pool(states, np.array([len(states)]))
        vectors.append(project(reader.bases[name], p, reader.power)[0])
    return np.concatenate(vectors), (2 * extra["evidence"] - 1).reshape(-1, 4).mean(1)


@pytest.mark.parametrize("wide,power", [(True, 0.0), (False, 0.25)])
def test_eager_prefix_projections_against_unpadded_batch_and_separate_scores(wide, power):
    model = stack(wide, power)
    channel = model.session()
    turn = channel.stream()
    x = samples(7)
    for i in range(1, 8):
        turn.push(x[1280 * (i - 1) : 1280 * i])
        vector, quality = batch(model, x[: 1280 * i])
        np.testing.assert_allclose(turn.vector(), vector, atol=7e-5, rtol=0)
        scores = []
        row = torch.from_numpy(vector)[None]
        with torch.no_grad():
            for head, scale in model.reader.heads:
                scores.append(head(row, torch.zeros_like(row))[0][0] * scale)
        out = torch.stack(scores)
        torch.testing.assert_close(turn.scores(), out, rtol=0, atol=7e-5)
        packet = turn.bridge_ticks()
        torch.testing.assert_close(packet.hidden[-1], center(out), rtol=0, atol=7e-5)
        np.testing.assert_allclose(packet.quality.numpy(), quality, atol=1e-6)
        assert packet.energy.shape == (i,) and packet.hidden.shape == (i, 8)
        assert not packet.hidden.requires_grad and len(channel.history.history) == 0
    previous = turn.scores().clone()
    torch.testing.assert_close(channel.commit(turn), previous, rtol=0, atol=0)
    assert len(channel.history.history) == 1


def test_context_cancels_stale_turns_and_uses_only_last_eight_accepted_turns():
    model = stack()
    channel = model.session()
    x = samples(2)
    initial = channel.stream()
    with pytest.raises(ValueError):
        channel.commit(initial)
    initial.push(x)
    before = initial.scores().clone()
    other = model.session()
    with pytest.raises(ValueError):
        other.commit(initial)
    channel.cancel(initial)
    assert len(channel.history.history) == 0
    with pytest.raises(ValueError):
        initial.push(x)
    with pytest.raises(ValueError):
        channel.commit(initial)
    rows = []
    for i in range(10):
        turn = channel.stream()
        with pytest.raises(ValueError):
            channel.stream()
        turn.push(x if not i else samples(1, 804 + i))
        ref = (
            np.zeros(40, np.float32) if not rows else np.sum(rows[-8:], 0) / (min(8, len(rows)) + 2)
        )
        actual = turn.scores()
        torch.testing.assert_close(
            actual, model.reader.score(turn.vector(), ref), rtol=0, atol=1e-6
        )
        if not i:
            torch.testing.assert_close(before, actual, rtol=0, atol=0)
        rows.append(turn.vector().copy())
        channel.commit(turn)
        with pytest.raises(ValueError):
            channel.commit(turn)
    assert len(channel.history.history) == 8
    last = channel.stream()
    last.push(x)
    assert not torch.equal(last.scores(), before)
    channel.reset()
    with pytest.raises(ValueError):
        channel.commit(last)
    fresh = channel.stream()
    fresh.push(x)
    torch.testing.assert_close(fresh.scores(), before, rtol=0, atol=0)


def test_prefix_and_returned_arrays_cannot_change_earlier_decisions():
    model = stack()
    turn = model.stream()
    x = samples(5)
    turn.push(x[:2560])
    prefix = turn.bridge_ticks()
    stored = prefix.hidden.clone()
    prefix.hidden.zero_()
    turn.scores().zero_()
    turn.vector().fill(0)
    turn.push(x[2560:])
    batch_turn = model.stream()
    batch_turn.push(x)
    torch.testing.assert_close(turn.bridge_ticks().hidden[:2], stored, rtol=0, atol=0)
    for a, b in zip(turn.bridge_ticks(), batch_turn.bridge_ticks(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_invalid_audio_and_geometry_fail_before_history_changes():
    model = stack()
    channel = model.session()
    turn = channel.stream()
    for fn in (turn.vector, turn.scores, turn.bridge_ticks):
        with pytest.raises(ValueError):
            fn()
    for x in (
        samples(0),
        samples(1).astype(float),
        samples(2)[:-1],
        samples(1)[None],
        np.full(1280, np.nan, np.float32),
    ):
        with pytest.raises(ValueError):
            turn.push(x)
    assert not len(channel.history.history)
    r = model.reader
    for names, bases, power, heads in (
        (r.names[1:], r.bases, r.power, r.heads),
        (r.names, {}, r.power, r.heads),
        (r.names, r.bases, 2, r.heads),
        (r.names, r.bases, r.power, r.heads[:-1]),
        (r.names, r.bases, r.power, [*r.heads[:2], (r.heads[-1][0], float("nan"))]),
    ):
        with pytest.raises(ValueError):
            live.SpeakerReadout(names, bases, power, heads)
    with pytest.raises(ValueError):
        live.SpeakerStream(model.anchor.anchor, model.wave, r)


@pytest.mark.parametrize("wide", [True, False])
def test_anchor_at_each_prefix_is_the_original_stream_and_never_a_mutable_alias(wide):
    model = stack(wide)
    turn = model.stream()
    x = samples(5, 77)
    with pytest.raises(ValueError):
        turn.last_anchor()
    acoustic = None
    cache = None
    base = model.anchor.anchor if wide else model.anchor
    for tick in x.reshape(-1, 1280):
        turn.push(tick)
        features, _, acoustic = extract_causal_frames(tick, acoustic)
        with torch.inference_mode():
            expected, cache = base.encode(torch.from_numpy(features)[None], cache)
        actual = turn.last_anchor()
        torch.testing.assert_close(actual, expected[0, 0], rtol=0, atol=0)
        actual.zero_()
        torch.testing.assert_close(turn.last_anchor(), expected[0, 0], rtol=0, atol=0)
