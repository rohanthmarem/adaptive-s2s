from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from inkling_duplex.tone_memory import GATED_VIEWS, TICK, ToneAdapter, ToneMemory, cutoff_batch


def inputs(rows=3, views=5):
    rng = torch.Generator().manual_seed(220)
    return torch.randn(rows, 12, generator=rng), torch.randn(rows, views, 192, generator=rng)


def active(views=5):
    layer = ToneAdapter(12, views=views, seed=83)
    rng = torch.Generator().manual_seed(94)
    with torch.no_grad():
        layer.out.copy_(torch.randn(layer.out.shape, generator=rng) / 4)
    return layer


def test_local_seed_zero_gate_and_learning_path():
    h, audio = inputs()
    state = torch.random.get_rng_state()
    layer = ToneAdapter(12, seed=32)
    other = ToneAdapter(12, seed=32)
    assert torch.equal(state, torch.random.get_rng_state())
    assert sum(p.numel() for p in layer.parameters()) == 2 * 32 * (12 + 960)
    for p, q in zip(layer.parameters(), other.parameters(), strict=True):
        assert p.dtype == torch.float32 and torch.equal(p, q)
    y = layer(h, audio)
    assert torch.equal(y, h)
    y.square().mean().backward()
    assert layer.out.grad.count_nonzero()
    assert not layer.query.grad.count_nonzero()
    assert not layer.key_value.grad.count_nonzero()
    with torch.no_grad():
        layer.out.sub_(layer.out.grad)
    layer.zero_grad(set_to_none=True)
    layer(h, audio).square().mean().backward()
    for grad in (layer.out.grad, layer.query.grad, *layer.key_value.grad.chunk(2)):
        assert torch.isfinite(grad).all() and grad.count_nonzero()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_independent_null_and_tone_softmax_under_autocast(dtype):
    h, audio = (x.to(dtype) for x in inputs())
    layer = active()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = layer(h, audio)
    fp32 = layer(h.float(), audio.float())
    assert torch.equal(actual, fp32.to(dtype))
    expected = []
    for state, features in zip(h.float(), audio.float(), strict=True):
        q = layer.query @ (state / (state.square().mean() + 1e-6).sqrt())
        k, v = (layer.key_value @ features.flatten()).chunk(2)
        pieces = []
        for query, key, value in zip(q.split(8), k.split(8), v.split(8), strict=True):
            scores = torch.stack([torch.zeros(()), query.dot(key) / 8**0.5])
            pieces.append(scores.softmax(0)[1] * query * value)
        expected.append(state + layer.out @ torch.cat(pieces))
    assert actual.dtype == dtype
    torch.testing.assert_close(fp32, torch.stack(expected), atol=2e-6, rtol=1e-5)


def test_single_tone_key_competes_with_null_and_text_changes_sign():
    layer = ToneAdapter(12)
    with torch.no_grad():
        for p in layer.parameters():
            p.zero_()
        layer.query[0, 0] = layer.out[0, 0] = 1
        layer.key_value[0, 0] = layer.key_value[32, 1] = 1
    h = torch.ones(3, 12)
    audio = torch.zeros(3, 5, 192)
    audio[:, 0, 0] = torch.tensor([-8.0, 0.0, 8.0])
    audio[:, 0, 1] = 1
    delta = layer(h, audio) - h
    assert 0 < delta[0, 0] < delta[1, 0] < delta[2, 0] < 1
    assert (layer(-h, audio) + h)[:, 0].lt(0).all()
    assert not delta[:, 1:].count_nonzero()


def test_missing_and_disabled_preserve_bits_and_gradients():
    layer = active()
    h, audio = inputs()
    h[0, 1] = -0.0
    h.requires_grad_()
    audio.requires_grad_()
    assert layer(h) is h
    assert layer(h, audio, enabled=False) is h
    valid = torch.tensor([False, True, False])
    result = layer(h, audio, valid)
    assert torch.equal(result[~valid].view(torch.int32), h[~valid].view(torch.int32))
    assert not torch.equal(result[valid], h[valid])
    result.sum().backward()
    assert not audio.grad[~valid].count_nonzero()
    assert audio.grad[valid].count_nonzero()
    assert torch.equal(h.grad[~valid], torch.ones_like(h[~valid]))


def test_cached_inference_rows_allow_adapter_gradients_and_ignore_unavailable_padding():
    layer = active()
    with torch.inference_mode():
        h, audio = inputs()
        valid = torch.tensor([False, True, True])
        padded = audio.masked_fill(~valid[:, None, None], float("nan"))
    expected = layer(h, audio)
    actual = layer(h, padded, valid)
    assert torch.equal(actual[0], h[0])
    assert torch.equal(actual[1:], expected[1:])
    (actual.sum() + expected.sum()).backward()
    assert all(torch.isfinite(p.grad).all() for p in layer.parameters())


@pytest.mark.parametrize("views", range(1, 6))
def test_live_offline_and_partial_tail_parity(views):
    layer = active(views)
    h, audio = inputs(7, views)
    stream = ToneMemory(views=views)
    absent = stream.cutoff(TICK - 1)
    first = h[:1]
    assert layer(first, absent) is first
    snapshots = [absent]
    for i, x in enumerate(audio):
        stream.push(x, (i + 1) * TICK)
        if i < 6:
            snapshots.append(stream.cutoff((i + 2) * TICK - 1))
    cutoffs = torch.arange(1, 8) * TICK - 1
    padded = audio.unsqueeze(0).expand(7, -1, -1, -1).clone()
    padded[torch.arange(7), torch.arange(7)] = float("nan")
    rows, valid = cutoff_batch(padded, cutoffs, lengths=torch.arange(7))
    assert valid.tolist() == [False] + [True] * 6
    assert torch.equal(rows[1:], audio[:6])
    live = torch.cat([layer(row[None], snap) for row, snap in zip(h, snapshots, strict=True)])
    torch.testing.assert_close(live, layer(h, rows, valid))
    assert stream.cutoff(3 * TICK).end_sample == 3 * TICK
    with pytest.raises(ValueError):
        stream.cutoff(2 * TICK)
    with pytest.raises(ValueError):
        cutoff_batch(padded, cutoffs + 1)


def test_cutoff_gradient_reaches_only_the_last_complete_tick():
    frames = torch.ones(3, 4, 5, 192, requires_grad=True)
    selected, _ = cutoff_batch(frames, torch.tensor([0, TICK, 4 * TICK - 1]))
    selected.sum().backward()
    expected = torch.zeros_like(frames)
    expected[1, 0] = expected[2, 2] = 1
    assert torch.equal(frames.grad, expected)


def test_snapshot_is_immutable_and_cannot_outlive_turn():
    h, audio = inputs()
    layer = active()
    memory = ToneMemory()
    memory.push(audio[0], TICK)
    snap = memory.cutoff(TICK + 1)
    before = layer(h[:1], snap)
    audio.zero_()
    memory.push(audio[1], 2 * TICK)
    assert torch.equal(before, layer(h[:1], snap))
    with pytest.raises(FrozenInstanceError):
        snap.sample = 0
    with pytest.raises(ValueError):
        snap.views[0, 0] = 9
    memory.cancel()
    with pytest.raises(RuntimeError):
        layer(h[:1], snap)
    with pytest.raises(RuntimeError):
        memory.push(audio[2], TICK)
    memory.reset()
    memory.push(audio[2], TICK)
    with pytest.raises(RuntimeError):
        layer(h[:1], snap)
    again = memory.cutoff(TICK)
    memory.reset()
    with pytest.raises(RuntimeError):
        layer(h[:1], again)
    orphan = memory.cutoff(0)
    del memory
    with pytest.raises(RuntimeError):
        layer(h[:1], orphan)


def test_gated_turn_uses_ordered_current_projection_not_logits_or_history():
    projection = np.arange(960, dtype=np.float32)
    reader = SimpleNamespace(keys=GATED_VIEWS, rank=192)
    session = SimpleNamespace(current=object())

    def require_current(turn):
        if turn.token is not session.current:
            raise ValueError("Closed turn")

    session.require_current = require_current
    turn = SimpleNamespace(
        token=session.current,
        session=session,
        model=SimpleNamespace(reader=reader),
        vector=lambda: projection.copy(),
        cues=[None, None],
    )
    stream = ToneMemory(turn)
    stream.capture()
    snap = stream.cutoff(2 * TICK + 12)
    np.testing.assert_array_equal(snap.views, projection.reshape(5, 192))
    with pytest.raises(ValueError):
        stream.cutoff(TICK)
    with pytest.raises(ValueError):
        stream.capture()
    with pytest.raises(RuntimeError):
        stream.push(snap.views, 3 * TICK)
    session.current = None
    with pytest.raises(ValueError):
        stream.capture()
    with pytest.raises(ValueError):
        _ = snap.views
    session.current = turn.token
    reader.keys = GATED_VIEWS[::-1]
    with pytest.raises(ValueError):
        stream.reset(turn)
    with pytest.raises(RuntimeError):
        _ = snap.views


def test_reject_bad_clock_and_shapes_without_advancing_state():
    _, audio = inputs()
    stream = ToneMemory()
    for bad in (True, 1.0, -1, 0, TICK - 1, 2 * TICK):
        with pytest.raises(ValueError):
            stream.push(audio[0], bad)
    for bad in (audio[0, :4], audio[0].T, audio[0].long(), audio[0] * float("inf")):
        with pytest.raises(ValueError):
            stream.push(bad, TICK)
    stream.push(audio[0], TICK)
    with pytest.raises(ValueError):
        stream.push(audio[1], TICK)
    for bad in (True, -1, 0.1, 2 * TICK):
        with pytest.raises(ValueError):
            stream.cutoff(bad)
    assert np.array_equal(stream.cutoff(TICK).views, audio[0].numpy())
    for wrong in (True, 0, 6):
        with pytest.raises(ValueError):
            ToneMemory(views=wrong)
        with pytest.raises(ValueError):
            ToneAdapter(12, views=wrong)


def test_bad_offline_clocks_masks_and_alignment_fail_closed():
    h, audio = inputs()
    layer = active()
    ticks = audio.unsqueeze(1)
    samples = torch.full((3,), TICK)
    for bad in (samples.float(), samples[:1], -samples, 2 * samples):
        with pytest.raises(ValueError):
            cutoff_batch(ticks, bad)
    with pytest.raises(ValueError):
        cutoff_batch(ticks, samples, lengths=torch.tensor([1, 0, 1]))
    empty, valid = cutoff_batch(ticks[:, :0], samples - 1)
    assert not valid.any() and torch.equal(layer(h, empty, valid), h)
    for bad in (audio[:, :-1], audio.view(3, -1), audio[:1], audio.double()):
        with pytest.raises(ValueError):
            layer(h, bad, enabled=False)
    for bad in (torch.ones(3), torch.ones(1, dtype=torch.bool)):
        with pytest.raises(ValueError):
            layer(h, audio, bad)
    with pytest.raises(ValueError):
        layer(h, None, torch.ones(3, dtype=torch.bool))
    with pytest.raises(ValueError):
        layer(h, audio * float("nan"))
    with pytest.raises(ValueError):
        layer.half()(h, audio)


def test_default_prefill_is_one_position_and_disabled_keeps_original_storage():
    layer = active()
    h, audio = inputs()
    sequence = h[:, None].repeat(1, 4, 1)
    norm = nn.Identity()
    with layer.prefill(norm, audio, enabled=False):
        assert norm(sequence) is sequence
    with layer.prefill(norm, audio):
        with pytest.raises(ValueError):
            with layer.prefill(norm, audio):
                pass
        result = norm(sequence)
    assert torch.equal(result[:, :-1], sequence[:, :-1])
    torch.testing.assert_close(result[:, -1], layer(h, audio))
    assert norm(sequence) is sequence


@pytest.mark.parametrize("keyword", [None, "x", "hidden_states"])
def test_single_norm_prefill_updates_only_requested_positions_and_unhooks(keyword):
    layer = active()
    h, audio = inputs()
    norm = nn.Identity()
    if keyword:
        class KeywordNorm(nn.Module):
            def forward(self, **kwargs):
                return kwargs[keyword]

        norm = KeywordNorm()
    sequence = h[:, None].repeat(1, 4, 1)
    positions = torch.tensor([0, 3, 2])
    expected = sequence.clone()
    expected[torch.arange(3), positions] = layer(h, audio)

    def run():
        return norm(**{keyword: sequence}) if keyword else norm(sequence)

    with layer.prefill(norm, audio, positions=positions):
        assert torch.equal(run(), expected)
        with pytest.raises(RuntimeError):
            run()
    assert run() is sequence
    assert torch.equal(sequence, h[:, None].expand(-1, 4, -1))
    with pytest.raises(RuntimeError):
        with layer.prefill(norm, audio):
            pass
    with pytest.raises(ValueError):
        with layer.prefill(norm, audio, positions=positions + 1):
            run()
    assert run() is sequence
