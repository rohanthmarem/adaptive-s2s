import numpy as np
import pytest
import torch

from adaptive_s2s.affect_runtime import SAMPLES
from adaptive_s2s.causal_frontend import CausalSpeechStem
from adaptive_s2s.chunk_acoustics import WaveContext
from adaptive_s2s.chunk_teacher import Geometry, OfflineContext, convert, merge
from adaptive_s2s.fused_listener import FusedListener, ListenerSession, Readout
from adaptive_s2s.listener_reference import ReferenceHead, pool
from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect
from inkling_duplex.listener_slots import ListenerSlots, center
from inkling_duplex.turn_encoder import TurnEncoder
from scripts.v6_reply_stream import slots


def readers(width):
    return [
        Readout(
            ReferenceHead(width, 12, 0, True),
            np.full(width, 0.01, np.float32),
            np.full(width, 0.4, np.float32),
            temp,
        )
        for temp in (0.8, 1.0, 1.3)
    ]


@pytest.fixture
def runtime():
    torch.manual_seed(885)
    geometry = Geometry(width=24, heads=3, prefix=2, history=3, groups=4, kernel=5, rank=4)
    trunk = WaveContext(CausalSpeechStem(), merge(convert(OfflineContext(geometry))))
    model = FusedListener(StreamingAffect(EncoderConfig(width=16, layers=2)), trunk)
    return ListenerSlots(model, readers(80), readers(32))


def signal(n):
    return np.random.default_rng(451).normal(0, 0.08, n * SAMPLES).astype(np.float32)


def test_center_retains_all_channels_and_removes_common_mode():
    scores = torch.arange(24, dtype=torch.float32).reshape(3, 8)
    torch.testing.assert_close(center(scores), torch.arange(8) - 3.5)
    torch.testing.assert_close(
        center(scores + torch.tensor([[3.0], [-8.0], [11.0]])), center(scores)
    )
    for bad in (scores[:2], scores[:, 1:], scores.double(), scores * float("nan")):
        with pytest.raises(ValueError):
            center(bad)


def test_replay_matches_one_score_per_80ms_prefix(runtime):
    pcm = signal(7)
    unit = TurnEncoder(runtime)
    ready, mode = unit.take(np.append(pcm, np.ones(9, np.float32)), "one")
    assert mode == "replay"
    cues = ready.bridge_ticks()
    history = ListenerSession(runtime.model, runtime.heads)
    check = runtime.model.stream()
    full = []
    anchor = []
    with torch.inference_mode():
        for block in pcm.reshape(-1, SAMPLES):
            check.push(block)
            full.append(center(history.score(check)))
            states = check.bridge_ticks().hidden[:, :16]
            x = pool(states.numpy(), np.array([len(states)]))[0]
            trial = []
            for r in runtime.anchor_heads:
                z = torch.from_numpy(r.normalize(x))[None]
                trial.append(r.head(z, torch.zeros_like(z)) * r.temperature_scale)
            anchor.append(center(torch.cat(trial)))
    torch.testing.assert_close(cues.hidden, torch.stack(full))
    torch.testing.assert_close(ready.anchor_ticks().hidden, torch.stack(anchor))
    torch.testing.assert_close(ready.raw_ticks(), check.bridge_ticks())
    result = slots(cues, len(pcm), 8)[0]
    baseline = slots(check.bridge_ticks(), len(pcm), 40)[0]
    assert result.shape == (2, 12)
    torch.testing.assert_close(result[:, -4:], baseline[:, -4:])
    torch.testing.assert_close(
        result[:, :8], torch.stack([cues.hidden[:4].mean(0), cues.hidden[4:].mean(0)])
    )
    torch.testing.assert_close(result[:, -3], torch.tensor([0.32, 0.24]))


def test_tail_swap_cannot_rewrite_a_prefix_and_streams_start_cold(runtime):
    x = signal(9)
    one = runtime.stream()
    one.push(x[: 4 * SAMPLES])
    partial = one.bridge_ticks().hidden.clone()
    one.push(x[4 * SAMPLES :])
    other = runtime.stream()
    other.push(np.concatenate((x[: 4 * SAMPLES], -x[4 * SAMPLES :])))
    for turn in (one, other):
        torch.testing.assert_close(turn.bridge_ticks().hidden[:4], partial, rtol=0, atol=0)
    assert not torch.equal(one.bridge_ticks().hidden[4:], other.bridge_ticks().hidden[4:])
    final = runtime.stream()
    final.push(x)
    torch.testing.assert_close(final.bridge_ticks(), one.bridge_ticks(), atol=0, rtol=0)


def test_invalid_last_block_does_not_partially_mutate_stream(runtime):
    active = runtime.stream()
    with pytest.raises(ValueError):
        active.bridge_ticks()
    active.push(signal(1))
    expected = active.bridge_ticks().hidden.clone()
    bad = signal(4)
    bad[-1] = np.inf
    for x in (
        bad,
        signal(1).astype(float),
        signal(2)[:-1],
        signal(2)[:, None],
        np.empty(0, np.float32),
    ):
        with pytest.raises(ValueError):
            active.push(x)
    assert torch.equal(active.bridge_ticks().hidden, expected)


def test_fast_path_does_not_require_older_readouts(runtime):
    live = ListenerSlots(runtime.model, runtime.heads)
    turn = live.stream()
    turn.push(signal(1))
    assert turn.bridge_ticks().hidden.shape == (1, 8)
    with pytest.raises(ValueError):
        turn.anchor_ticks()
    for bad in (runtime.heads[:2], readers(83)):
        with pytest.raises(ValueError):
            ListenerSlots(runtime.model, bad)
        with pytest.raises(ValueError):
            ListenerSlots(runtime.model, runtime.heads, bad)
