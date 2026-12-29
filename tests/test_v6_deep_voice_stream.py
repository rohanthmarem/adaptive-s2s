from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import v6_deep_voice_stream as stream


def test_committed_pair_and_layer_bindings():
    assert stream.protocol()["verification"] == stream.baseline.protocol()["verification"]
    assert stream.LAYERS == (8, 16, 24)
    values = {k: i for i, k in enumerate(("small", "wide_delta", "wf8", "wf16", "pair24"))}
    projection = stream.aliases(dict(reversed(list(values.items()))))
    assert tuple(projection) == stream.BRANCHES
    assert list(projection.values()) == list(range(5))
    with pytest.raises(ValueError):
        stream.aliases(values | {"wf24": 4})
    values["acted24"] = values.pop("pair24")
    with pytest.raises(ValueError):
        stream.aliases(values)


@pytest.mark.parametrize(
    "change",
    [{"layers": [8, 16, 20]}, {"arms": ["acted"]}, {"primary": "earlier"}, {"no_default": False}],
)
def test_incompatible_registration_rejected(change, monkeypatch):
    source = stream.CFG | change
    monkeypatch.setattr(stream, "CFG", source)
    monkeypatch.setattr(stream, "committed", lambda _: source)
    with pytest.raises(ValueError):
        stream.protocol()


@torch.inference_mode()
def test_full_depth_keeps_last_not_penultimate_and_is_causal():
    torch.manual_seed(30002)
    wave = stream.pool.wave
    geo = wave.Geometry(
        width=16, heads=2, groups=2, kernel=8, buckets=16, distance=48, taps=(8, 16, 20, 24), rank=2
    )
    context = wave.GatedContext(geo, True).eval().requires_grad_(False)
    selected = stream.live.SelectedContext(context, stream.LAYERS)
    frames = torch.randn(2, 16, 512)
    reference = context(frames.half().float())
    assert not torch.allclose(reference[2], reference[3])
    actual = selected(frames)
    state = None
    outputs = []
    for start in range(0, 16, 4):
        latest, state = selected.step(frames[:, start : start + 4], state)
        outputs.append(latest)
    for i, j in enumerate((0, 1, 3)):
        assert torch.equal(actual[i], reference[j])
        torch.testing.assert_close(
            torch.cat([block[i] for block in outputs], dim=1), actual[i], atol=5e-5, rtol=1e-5
        )
    frames[:, 8:] *= -9
    for old, new in zip(actual, selected(frames), strict=True):
        assert torch.equal(old[:, :8], new[:, :8])


def test_no_wrong_readout_or_duplicate_timing(monkeypatch, tmp_path):
    with pytest.raises(ValueError):
        stream.build(object())
    monkeypatch.setattr(stream, "ROOT", tmp_path)
    with pytest.raises(ValueError):
        stream.run(False)


def test_archived_timing_has_the_same_pcm_order_and_cannot_be_replaced(tmp_path, monkeypatch):
    path = tmp_path / "pieces.npz"
    calls = []
    session = SimpleNamespace(reset=lambda: calls.append(-1))

    def loader(a, b):
        assert a + 1 == b
        return [np.full(stream.SAMPLES * (a + 1), a, np.float32)]

    def push(s, pcm):
        assert s is session
        i = int(pcm[0])
        calls.append(i)
        return np.full(960, i, np.float32), np.full((3, 8), i, np.float32), [1.0] * (i + 1)

    monkeypatch.setattr(stream.trace, "feed", push)
    order = np.array([2, 0, 1])
    spec = {"arm": "pair"}
    args = (path, spec, session, order, [1, 2, 3], loader)
    identity = stream.capture(*args)
    assert calls == [-1, 2, 0, 1]
    y, x, t = stream.trace.read_trace(path, spec, identity, [3, 1, 2])
    np.testing.assert_array_equal(y[:, 1, 2], order)
    np.testing.assert_array_equal(x[:, 63], order)
    assert t == [[1.0] * 3, [1.0], [1.0] * 2]
    with pytest.raises(ValueError):
        stream.capture(*args)
    assert calls == [-1, 2, 0, 1]
    with pytest.raises(ValueError):
        stream.trace.read_trace(path, spec, identity, [2, 1, 3])
    with pytest.raises(ValueError):
        stream.capture(tmp_path / "short.npz", spec, session, order, [1, 2, 4], loader)


@torch.inference_mode()
def test_actual_speech_output_uses_causal_angular_frames():
    from adaptive_s2s.causal_frontend import CausalSpeechStem

    torch.manual_seed(454)
    geometry = stream.pool.wave.Geometry(
        width=12, heads=3, groups=3, kernel=8, buckets=16, distance=48, taps=(8, 16, 20, 24), rank=2
    )
    context = stream.pool.wave.GatedContext(geometry, causal=True).eval().requires_grad_(False)
    speech = stream.directional_speech(CausalSpeechStem(), context)
    pcm = torch.randn(2, 3 * 1280)
    latent = speech.stem.features(pcm)[0]
    raw = context(latent.half().float())
    assert torch.equal(speech(pcm), torch.nn.functional.normalize(raw[-1], dim=-1))
    assert speech.layers == (8, 16, 24)
    chunks = []
    state = None
    for chunk in pcm.split(1280, dim=1):
        y, state = speech.step(chunk, state)
        chunks.append(y)
    torch.testing.assert_close(torch.cat(chunks, 1), speech(pcm), rtol=0, atol=5e-5)
