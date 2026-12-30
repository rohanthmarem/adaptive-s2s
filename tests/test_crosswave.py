from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from adaptive_s2s import crosswave as wave

SHAPE = wave.Geometry(stem=8, width=16, heads=4, groups=4, taps=(1, 2, 3, 4), rank=2)


@pytest.fixture
def teacher():
    torch.manual_seed(2956)
    return wave.Context(SHAPE).requires_grad_(False).eval()


@pytest.fixture
def stem():
    torch.manual_seed(2957)
    return wave.Stem(SHAPE).requires_grad_(False).eval()


def same(actual, expected, atol=0):
    assert len(actual) == len(expected) > 0
    for left, right in zip(actual, expected, strict=True):
        torch.testing.assert_close(left, right, atol=atol, rtol=0)


def stacked(parts):
    return tuple(torch.cat(group, 1) for group in zip(*parts, strict=True))


def test_registered_geometry():
    shape = wave.Geometry()
    assert shape.primary == (8, 15, 18)
    assert shape.taps == (8, 12, 15, 18)
    with torch.device("meta"):
        stem = wave.Stem()
        context = wave.Context(causal=True)
    assert sum(p.numel() for m in (stem, context) for p in m.parameters()) == 365719040
    assert all(c.bias is not None for c in stem.convs)
    assert all(isinstance(norm, torch.nn.LayerNorm) for norm in stem.norms)


@pytest.mark.parametrize(
    "change",
    [
        {"width": 17},
        {"groups": 3},
        {"heads": 0},
        {"kernel": 7},
        {"rank": 17},
        {"stem": False},
        {"taps": ()},
        {"taps": (1, 2, 2, 4)},
        {"taps": (1, 3, 2, 4)},
        {"taps": (1, 2, 3, 49)},
    ],
)
def test_invalid_geometry(change):
    with pytest.raises(ValueError):
        replace(SHAPE, **change)


def test_stem_uses_original_bias_and_per_frame_normalization(stem):
    pcm = torch.randn(2, 7 * 1280) * 0.04
    y = F.pad(pcm, (80, 0))[:, None] * 32
    for i, stride in enumerate((5, 2, 2, 2, 2, 2, 2)):
        layer, norm = stem.convs[i], stem.norms[i]
        y = F.conv1d(y, layer.weight, layer.bias, stride=stride).transpose(1, 2)
        y = F.layer_norm(y, (SHAPE.stem,), norm.weight, norm.bias, 1e-5)
        y = F.gelu(y).transpose(1, 2)
    frames, tail = stem.features(pcm)
    assert frames.shape == (2, 28, SHAPE.stem)
    assert torch.equal(frames, y.transpose(1, 2))
    assert torch.equal(tail, pcm[:, -80:])
    assert tail.untyped_storage().nbytes() == 2 * 80 * 4
    pieces, past = [], None
    for chunk in pcm.split((320, 960, 2560, 5120), 1):
        x, past = stem.features(chunk, past)
        pieces.append(x)
    torch.testing.assert_close(torch.cat(pieces, 1), frames, rtol=0, atol=2e-5)
    assert torch.equal(past, tail)
    changed = pcm.clone()
    changed[:, 1280:] *= -1
    assert torch.equal(stem(changed)[0][:, :4], frames[:, :4])


def direct(teacher, x):
    b, n, _ = x.shape
    s = teacher.shape
    h = teacher.project(teacher.norm(x))
    kernel = teacher.position.weight.clone()
    kernel[..., s.kernel // 2 + 1 :] = 0
    pos = F.conv1d(
        h.transpose(1, 2),
        kernel,
        teacher.position.bias,
        padding=s.kernel // 2,
        groups=s.groups,
    )
    h = h + F.gelu(pos[:, :, :-1].transpose(1, 2))
    outputs = []
    for block in teacher.blocks:
        z = block.norm(h)
        q, k, v = [
            op(z).reshape(b, n, s.heads, -1).transpose(1, 2) for op in (block.q, block.k, block.v)
        ]
        values = []
        for end in range(4, n + 1, 4):
            dots = q[:, :, end - 4 : end] @ k[:, :, :end].transpose(-1, -2)
            probabilities = (dots / (s.width // s.heads) ** 0.5).softmax(-1)
            values.append(probabilities @ v[:, :, :end])
        context = torch.cat(values, 2).transpose(1, 2).reshape(b, n, -1)
        h = h + block.out(context)
        h = h + block.outer(F.gelu(block.inner(block.ff_norm(h))))
        outputs.append(h)
    return tuple(outputs)


def test_cropped_position_matches_full_bias_and_independent_tick_attention(teacher):
    teacher.position.bias.copy_(torch.linspace(-2, 2, SHAPE.width))
    raw = wave.raw(teacher)
    assert torch.equal(raw.position.weight, teacher.position.weight[..., :65])
    assert torch.equal(raw.position.bias, teacher.position.bias)
    frames = torch.randn(2, 76, SHAPE.stem)
    same(raw(frames), direct(teacher, frames), 2e-5)
    same(raw(frames), wave.convert(teacher).eval()(frames))


def test_padded_keys_and_positional_inputs_are_inert(teacher):
    x = torch.randn(3, 40, SHAPE.stem)
    lengths = torch.tensor([4, 20, 40])
    altered = x.clone()
    altered[0, 4:] = torch.nan
    altered[1, 20:] = 1e6
    for model in (teacher, wave.raw(teacher)):
        values = model(x, lengths)
        same(values, model(altered, lengths))
        for i, end in enumerate(lengths.tolist()):
            assert all(not t[i, end:].count_nonzero() for t in values)
            single = model(x[i : i + 1, :end])
            same(tuple(t[i : i + 1, :end] for t in values), single, 1e-5)


def test_stream_keeps_only_left_position_tail_and_per_layer_keys_values(teacher):
    x = torch.randn(2, 260, SHAPE.stem)
    model = wave.raw(teacher)
    expected = model(x)
    shifted = x.clone()
    shifted[:, 128:] *= -3
    first = tuple(v[:, :128] for v in expected)
    same(first, tuple(v[:, :128] for v in model(shifted)))
    same(first, model(x[:, :128]), 1e-5)
    assert not torch.equal(teacher(x)[0][:, :128], teacher(shifted)[0][:, :128])
    parts = []
    state = None
    for end in range(4, 261, 4):
        out, state = model.step(x[:, end - 4 : end], state)
        parts.append(out)
        assert state.offset == end
        assert len(state.layers) == SHAPE.depth
        assert state.tail.shape == (2, SHAPE.width, 64)
        assert not state.tail.requires_grad
        assert state.tail.untyped_storage().nbytes() == state.tail.numel() * 4
        for kv in state.layers:
            for value in kv:
                assert value.shape == (2, SHAPE.heads, end, SHAPE.width // SHAPE.heads)
                assert value.untyped_storage().nbytes() == value.numel() * 4
    same(stacked(parts), expected, 2e-5)
    projected = model.project(model.norm(x[:, -64:])).transpose(1, 2)
    torch.testing.assert_close(state.tail, projected, rtol=0, atol=1e-6)
    same(parts[0], model.step(x[:, :4])[0])
    same(model.step(x[:, :4], state)[0], model.step(x[:, :4], state)[0])


@pytest.mark.parametrize("layers", [None, (1, 2, 3), (1, 2, 4)])
def test_speech_taps_match_fp16_boundary_and_state_reset(stem, teacher, layers):
    pcm = torch.randn(2, 6 * 1280) * 0.02
    model = wave.raw(teacher)
    speech = wave.Speech(stem, model, layers)
    selected = layers or (1, 3, 4)
    assert speech.layers == selected
    frames = stem.features(pcm)[0]
    taps = model(frames.half().float())
    expected = tuple(taps[i - 1] for i in selected)
    same(speech(pcm), expected)
    assert not torch.equal(model(frames)[0], taps[0])
    padded = speech(pcm, torch.tensor([2, 6]))
    assert all(not y[0, 8:].count_nonzero() for y in padded)
    parts, state = [], None
    for tick in pcm.split(1280, 1):
        out, state = speech.step(tick, state)
        parts.append(out)
    same(stacked(parts), expected, 0.003)
    assert torch.equal(state.waveform, pcm[:, -80:])
    assert state.context.offset == 24
    same(speech.step(pcm[:, :1280])[0], parts[0])
    with pytest.raises(ValueError):
        speech.step(pcm[:, :1280], replace(state, context=None))


def test_trainable_boundaries_gradient_atomic_reload_and_nonzero_fold(teacher, tmp_path):
    original = {k: v.clone() for k, v in teacher.state_dict().items()}
    student = wave.convert(teacher)
    assert set(student.adaptation()) == {
        k
        for k, _ in student.named_parameters()
        if k.startswith(("position.", "norm."))
        or ".norm." in k
        or ".ff_norm." in k
        or k.endswith((".up.weight", ".down.weight"))
    }
    d = SHAPE.width
    expected = (65 * d * d // SHAPE.groups + d + 2 * SHAPE.stem) + SHAPE.depth * (
        18 * d * SHAPE.rank + 4 * d
    )
    assert sum(p.numel() for p in student.parameters() if p.requires_grad) == expected
    x = torch.randn(2, 20, SHAPE.stem)
    lengths = torch.tensor([12, 20])
    loss = sum(y.square().mean() for y in student(x, lengths))
    loss.backward()
    for p in student.parameters():
        assert (p.grad is not None) == p.requires_grad
        if p.grad is not None:
            assert p.grad.isfinite().all()
    assert not any(p.grad is not None for p in teacher.parameters())
    student.eval()
    with torch.no_grad():
        for p in student.parameters():
            if p.requires_grad:
                p.add_(torch.randn_like(p) * 0.03)
    assert all(torch.equal(v, original[k]) for k, v in teacher.state_dict().items())
    before = student(x)
    assert not torch.equal(before[0], wave.raw(teacher)(x)[0])
    file = tmp_path / "adapter.pt"
    torch.save(student.adaptation(), file)
    values = torch.load(file, map_location="cpu", weights_only=True)
    fresh = wave.convert(teacher).eval()
    prior = fresh.adaptation()
    bad = dict(values)
    last = next(reversed(bad))
    bad[last] = torch.full_like(bad[last], torch.inf)
    with pytest.raises(ValueError):
        wave.load_adaptation(fresh, bad)
    assert all(torch.equal(prior[k], v) for k, v in fresh.adaptation().items())
    bad.pop(last)
    with pytest.raises(ValueError):
        wave.load_adaptation(fresh, bad)
    _, old = fresh.step(x[:, :4])
    wave.load_adaptation(fresh, values)
    with pytest.raises(ValueError):
        fresh.step(x[:, 4:8], old)
    same(before, fresh(x))
    _, prior_state = fresh.step(x[:, :4])
    folded = wave.merge(fresh)
    assert not folded.training
    assert not folded.adaptation()
    assert not any(isinstance(m, wave.UpdateLinear) for m in folded.modules())
    same(folded(x), before, 2e-5)
    with pytest.raises(ValueError):
        folded.step(x[:, 4:8], prior_state)
    with pytest.raises(ValueError):
        wave.load_adaptation(folded, values)


def test_reject_foreign_malformed_or_partial_cache(teacher):
    model = wave.raw(teacher)
    x = torch.randn(1, 4, SHAPE.stem)
    _, state = model.step(x)
    for bad in (
        replace(state, offset=0),
        replace(state, offset=5),
        replace(state, offset=8),
        replace(state, tail=state.tail[:, :, :-1]),
        replace(state, tail=state.tail.double()),
        replace(state, layers=state.layers[1:]),
        replace(state, layers=(state.layers[0][:1], *state.layers[1:])),
        replace(state, layers=(tuple(v.half() for v in state.layers[0]), *state.layers[1:])),
        wave.raw(teacher).step(x)[1],
    ):
        with pytest.raises(ValueError):
            model.step(x, bad)
    with pytest.raises(ValueError):
        model.step(x.repeat(2, 1, 1), state)


def test_reject_invalid_inputs_and_modes(teacher, stem):
    frames = torch.randn(1, 8, SHAPE.stem)
    model = wave.raw(teacher)
    for lengths in ([0], [1], [-4], [12], [4.0], [True], [[4]], [4, 4]):
        with pytest.raises(ValueError):
            model(frames, torch.tensor(lengths))
    malformed = (frames[:, :0], frames[:, :7], frames.double(), frames[:, :, :-1])
    for bad in (*malformed, frames * torch.nan):
        with pytest.raises(ValueError):
            model(bad)
    with pytest.raises(ValueError):
        teacher.step(frames[:, :4])
    with pytest.raises(ValueError):
        model.step(frames)
    with pytest.raises(ValueError):
        wave.convert(teacher).step(frames[:, :4])
    with pytest.raises(ValueError):
        wave.convert(model)
    with pytest.raises(ValueError):
        wave.convert(teacher.train())
    teacher.eval()
    with pytest.raises(ValueError):
        wave.Speech(stem, teacher)
    with pytest.raises(ValueError):
        wave.Speech(stem, wave.convert(teacher))
    for taps in ((1, 2), (1, 1, 3), (1, 3, 2), (1, 2, 5), (True, 2, 3), (2, 3, 4)):
        with pytest.raises(ValueError):
            wave.Speech(stem, model, taps)
    speech = wave.Speech(stem, model)
    pcm = torch.randn(1, 1280)
    for bad in (pcm[:, :0], pcm[:, :1279], pcm.double(), pcm * torch.inf):
        with pytest.raises(ValueError):
            speech.step(bad)
    with pytest.raises(ValueError):
        stem.features(pcm, pcm[:, -79:])
    with pytest.raises(ValueError):
        speech(pcm, torch.tensor([2]))
