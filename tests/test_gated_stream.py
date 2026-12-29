import numpy as np
import pytest
import torch

from adaptive_s2s import gated_stream as live
from adaptive_s2s import gated_wave as wave
from adaptive_s2s.causal_frontend import CausalSpeechStem
from adaptive_s2s.causal_prosody import extract_causal_frames
from adaptive_s2s.innovation import ChangeConfig, ChangePath, DualScale
from adaptive_s2s.listener_reference import pool
from adaptive_s2s.speaker_views import SpeakerViews, fit_projection, project
from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect

SHAPE = wave.Geometry(
    width=24, heads=3, groups=4, kernel=8, buckets=12, distance=16, taps=(1, 2, 3, 4), rank=4
)


def speech():
    torch.manual_seed(61)
    model = wave.GatedContext(SHAPE, causal=True)
    return live.GatedSpeech(CausalSpeechStem(), model, (1, 2, 4))


def prepared(full):
    acoustic = speech()
    model = StreamingAffect(EncoderConfig(width=16, layers=2))
    if full:
        wide = StreamingAffect(EncoderConfig(width=24, layers=3))
        shape = ChangeConfig(
            width=16, heads=4, layers=1, taps=(1, 2, 3), tapped_width=24, projection=8
        )
        model = DualScale(model, wide, ChangePath(shape), True)
    second = "wide_delta" if full else "small"
    names = ("small", second, "wf1", "wf2", "wf4")
    rng = np.random.default_rng(8180)
    bases = {}
    for name in dict.fromkeys(names):
        x = rng.standard_normal((29, 48 if name.startswith("wf") else 32)).astype("f")
        bases[name] = fit_projection(x, np.ones(29, bool), 8)
    heads = [(SpeakerViews(8, 16, 24, 0.3, 0.15), v) for v in (0.8, 1.0, 2.0)]
    return model, acoustic, names, bases, heads


@pytest.mark.parametrize("full,power", [(True, 0.25), (False, 0)])
@torch.inference_mode()
def test_online_state_matches_direct_five_view_calculation(full, power):
    anchor, audio, names, bases, heads = prepared(full)
    reader = live.reader(names, bases, power, heads, audio.layers)
    model = live.stream(anchor, audio, reader)
    session = model.session()
    previous = None
    for seed in (818, 919):
        x = np.random.default_rng(seed).normal(0, 0.07, 7 * 1280).astype("f")
        turn = session.stream()
        for block in np.split(x, 7):
            turn.push(block)
        latent, _ = audio.stem.features(torch.from_numpy(x)[None])
        taps = audio.context.trunk(latent.half().float())
        features, _, _ = extract_causal_frames(x)
        hidden, _ = anchor.encode(torch.from_numpy(features)[None])
        states = {
            "small": hidden[0, :, :16],
            "wide_delta": hidden[0, :, 16:],
            **{"wf" + str(i): t[0] for i, t in enumerate(taps, 1)},
        }
        vector = np.concatenate(
            [
                project(bases[k], pool(states[k].numpy(), np.array([len(states[k])])), power)[0]
                for k in names
            ]
        )
        np.testing.assert_allclose(turn.vector(), vector, atol=0.00055, rtol=0)
        torch.testing.assert_close(turn.last_anchor(), hidden[0, -1, :16], atol=2e-5, rtol=0)
        expected = reader.score(vector, np.zeros_like(vector) if previous is None else previous / 3)
        torch.testing.assert_close(turn.scores(), expected, atol=0.0006, rtol=0)
        assert torch.equal(turn.scores(), session.commit(turn))
        previous = vector
    session.reset()
    a = session.stream()
    a.push(x[:1280])
    session.cancel(a)
    with pytest.raises(ValueError):
        session.commit(a)
    b = session.stream()
    b.push(x[:1280])
    assert torch.equal(a.scores(), b.scores())


@torch.inference_mode()
def test_exact_cached_layers_and_binary16_boundary():
    net = speech()
    pcm = torch.randn(1, 1280 * 3) * 0.03
    features, _ = net.stem.features(pcm)
    taps = net.context.trunk(features.half().float())
    compare = net.context(features)
    for i, j in enumerate((0, 1, 3)):
        assert torch.equal(taps[j], compare[i])
    values, state = [], None
    for tick in pcm.split(1280, 1):
        result, state = net.step(tick, state)
        values.append(result)
    assert state.context.offset == 12
    torch.testing.assert_close(net(pcm), torch.cat(values, 1), atol=0.0002, rtol=0)
    assert not any(p.requires_grad for p in net.parameters())
    altered = pcm.clone()
    altered[:, 1280:] = 3
    torch.testing.assert_close(net(altered)[:, :4], net(pcm)[:, :4], rtol=0, atol=0)
    with pytest.raises(ValueError):
        net.step(pcm)


@pytest.mark.parametrize("layers", [(1, 2, 5), (1, 1, 4), (1, 3, 2), (1, 4), (4, 3, 1)])
def test_no_invalid_tap_combinations(layers):
    with pytest.raises(ValueError):
        live.GatedSpeech(CausalSpeechStem(), wave.GatedContext(SHAPE, causal=True), layers)


def test_never_allow_bidirectional_attention():
    with pytest.raises(ValueError):
        live.GatedSpeech(CausalSpeechStem(), wave.GatedContext(SHAPE), (1, 2, 4))


@pytest.mark.parametrize("bad", ["extra", "wrong_order", "absent", "mismatched_model", "unknown"])
def test_avoid_silent_branch_or_width_changes(bad):
    anchor, audio, names, bases, heads = prepared(True)
    if bad == "extra":
        bases["wf3"] = bases["wf4"]
    elif bad == "wrong_order":
        names = (*names[:2], "wf1", "wf4", "wf2")
    elif bad == "absent":
        bases.pop("small")
    elif bad == "unknown":
        names = ("small", "continued_delta", *names[2:])
        bases["continued_delta"] = bases.pop("wide_delta")
    else:
        audio = live.GatedSpeech(audio.stem, audio.context.trunk, (1, 3, 4))
    with pytest.raises(ValueError):
        live.stream(anchor, audio, live.reader(names, bases, 0, heads, (1, 2, 4)))
