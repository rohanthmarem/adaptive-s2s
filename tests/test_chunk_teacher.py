from dataclasses import replace

import pytest
import torch
from torch import nn

from adaptive_s2s.chunk_teacher import (
    CausalContext,
    Geometry,
    OfflineContext,
    RelativeBias,
    convert,
    load_adaptation,
    merge,
    slopes,
)


@pytest.fixture
def shape():
    torch.manual_seed(107)
    return Geometry(stem=16, width=24, heads=3, prefix=2, history=3, groups=4, kernel=5, rank=4)


def examples(shape):
    return torch.randn(2, 28, shape.stem)


def check_taps(reference, alternate, tolerance=4e-6):
    assert len(reference) == len(alternate) == 3
    for a, b in zip(reference, alternate, strict=True):
        torch.testing.assert_close(a, b, rtol=tolerance, atol=tolerance)


def test_exact_published_head_slopes_and_shared_scale():
    expected = [2**-i for i in range(1, 9)] + [2 ** (-i / 2) for i in (1, 3, 5, 7)]
    torch.testing.assert_close(slopes(12), torch.tensor(expected))
    shape = Geometry()
    assert (
        shape.stem,
        shape.width,
        shape.heads,
        shape.prefix,
        shape.history,
        shape.kernel,
        shape.rank,
    ) == (512, 768, 12, 10, 32, 19, 16)
    assert RelativeBias(shape).scale.shape == (1, 12, 1, 1)


def test_prefix_is_protected_but_reusable_and_all_four_current_frames_are_visible(shape):
    bias = RelativeBias(shape)
    bias.scale.data[0, 0] = -1
    b = bias(20, torch.tensor([20, 12]), causal=True)
    assert b.shape == (2, 3, 22, 22)
    assert torch.isneginf(b[:, :, :2, 2:]).all()
    assert (b[:, :, :, :2] == 0).all()
    assert torch.isfinite(b[:, :, 2:6, :6]).all()
    assert torch.isneginf(b[:, :, 2:6, 6:]).all()
    assert torch.isneginf(b[0, :, 18:, 2:6]).all()
    assert torch.isfinite(b[0, :, 18:, 6:]).all()
    assert torch.isneginf(b[1, :, 2:, 14:]).all()
    assert (b[0, 0, 2, :6] == 0).all()
    assert (b[0, 1, 2, 3:6] < 0).all()


def test_centred_position_cut_conserves_the_left_half_and_bias(shape):
    teacher = OfflineContext(shape)
    student = convert(teacher)
    assert isinstance(student, CausalContext)
    assert len(student.position) == 5
    for full, left in zip(teacher.position, student.position, strict=True):
        torch.testing.assert_close(left.weight, full.weight[:, :, :3])
        torch.testing.assert_close(left.bias, full.bias)
    assert not any(
        a.data_ptr() == b.data_ptr() for a in teacher.parameters() for b in student.parameters()
    )


def test_prefix_bulk_future_and_padding_equivalence(shape):
    model = convert(OfflineContext(shape)).eval()
    x = examples(shape)
    with torch.no_grad():
        padded = model(x, torch.tensor([28, 12]))
        short = model(x[:, :12])
        check_taps([t[:, :12] for t in padded], short)
        assert all(torch.count_nonzero(t[1, 12:]) == 0 for t in padded)
        y = x.clone()
        y[:, 12:] = 50 * torch.randn_like(y[:, 12:])
        check_taps([t[:, :12] for t in model(y)], short)


def test_teacher_is_bidirectional_and_never_sees_another_items_padding(shape):
    model = OfflineContext(shape).eval()
    x = examples(shape)
    with torch.no_grad():
        y = model(x, torch.tensor([28, 12]))
        short = model(x[:, :12])
        check_taps([t[1, :12] for t in y], [t[1] for t in short])
        assert not torch.allclose(y[-1][0, :12], short[-1][0])


def test_rollover_all_layers_reset_and_detached_bounded_caches(shape):
    model = convert(OfflineContext(shape)).eval()
    x = examples(shape)
    with torch.inference_mode():
        expected = model(x)
        state = None
        chunks = []
        for i, block in enumerate(x.split(4, 1)):
            out, state = model.step(block, state)
            chunks.append(out)
            assert len(state.tails) == 5 and len(state.memory) == 12
            assert all(t.shape == (2, 24, 2) for t in state.tails)
            n = shape.prefix + 4 * min(i + 1, shape.history)
            for key, value in state.memory:
                assert key.shape == value.shape == (2, 3, n, 8)
                for tensor in (key, value):
                    assert tensor.untyped_storage().nbytes() == tensor.nbytes
                    assert not tensor.requires_grad
        actual = [torch.cat(values, dim=1) for values in zip(*chunks, strict=True)]
        check_taps(expected, actual, 1.2e-5)
        check_taps(chunks[0], model.step(x[:, :4])[0])
        with pytest.raises(ValueError):
            model.step(x[:1, :4], state)
        with pytest.raises(ValueError):
            model.step(x[:, :4], replace(state, memory=state.memory[:-1]))


@pytest.mark.parametrize("lengths", ([4, 0], [8, 6], [32, 28], [28], [28.0, 24.0]))
def test_lengths_must_be_nonempty_complete_chunks_per_row(shape, lengths):
    with pytest.raises(ValueError):
        convert(OfflineContext(shape))(examples(shape), torch.tensor(lengths))


def test_step_accepts_single_complete_chunk_only(shape):
    model = convert(OfflineContext(shape)).eval()
    with torch.inference_mode(), pytest.raises(ValueError):
        model.step(examples(shape)[:, :8])


def test_causal_parameters_are_isolated_replayable_and_mergeable(shape):
    teacher = OfflineContext(shape)
    student = convert(teacher)
    x = examples(shape)
    loss = sum(t.square().mean() + t[:, :, 2].mean() for t in student(x))
    loss.backward()
    trained = {k: v for k, v in student.named_parameters() if v.requires_grad}
    assert not any(p.grad is not None for p in teacher.parameters())
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in trained.values())
    assert all(
        not t.requires_grad
        for k, t in student.named_parameters()
        if k.endswith(("qkv.weight", "fc2.bias", "project.weight"))
    )
    assert sum(k.endswith("up.weight") for k in trained) == 48
    assert "prefix" in trained and "bias.scale" in trained and "position.4.weight" in trained
    with torch.no_grad():
        for p in trained.values():
            p.add_(torch.randn_like(p) * 0.02)
    packet = student.adaptation()
    assert packet.keys() == trained.keys()
    clone = convert(teacher)
    load_adaptation(clone, packet)
    student.eval()
    clone.eval()
    with torch.inference_mode():
        before = student(x)
        check_taps(before, clone(x))
        merge(clone)
        check_taps(before, clone(x), 1.2e-5)
        assert isinstance(clone.blocks[0].attn.qkv, nn.Linear)
        assert not any("up.weight" in name for name, _ in clone.named_parameters())
    bad = dict(packet)
    bad.pop("prefix")
    with pytest.raises(ValueError):
        load_adaptation(student, bad)
    with pytest.raises(ValueError):
        load_adaptation(student, packet | {"prefix": packet["prefix"] * float("nan")})


def test_incompatible_checkpoint_cannot_be_silently_partially_loaded(shape):
    with pytest.raises(ValueError):
        OfflineContext.from_ssl({}, shape)
