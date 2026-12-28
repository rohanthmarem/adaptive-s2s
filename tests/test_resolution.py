import copy

import pytest
import torch

from adaptive_s2s.resolution import (
    DetailBranch,
    DetailConfig,
    FrameResolution,
    TeacherInput,
    frozen_taps,
    regroup,
)
from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect


@pytest.fixture()
def pair():
    torch.manual_seed(812)
    base = StreamingAffect(EncoderConfig(features=6, width=24, layers=3, heads=3, kernel=3))
    base.center.uniform_(-0.8, 0.8)
    base.scale.uniform_(0.1, 2.0)
    detail = DetailConfig(
        features=6, base_width=24, taps=(1, 2, 3), substep=6, width=24, heads=3, layers=2, hidden=24
    )
    return FrameResolution(base, DetailBranch(detail)), torch.randn(2, 36, 6)


def test_exact_backbone_and_tap_order(pair):
    model, frames = pair
    original = copy.deepcopy(model.base)
    taps = []

    def trace(module, args, result):
        taps.append(torch.nn.functional.layer_norm(result[0], (24,)))

    for layer in original.layers:
        layer.register_forward_hook(trace)
    output, states = original.encode(frames)
    branch_input, caches = frozen_taps(model.base, frames, model.detail.cfg.taps)
    assert isinstance(branch_input, TeacherInput)
    torch.testing.assert_close(output, branch_input.taps[-1], atol=0.0, rtol=0.0)
    torch.testing.assert_close(taps, list(branch_input.taps), atol=0.0, rtol=0.0)
    torch.testing.assert_close(branch_input.frames, (frames - model.base.center) / model.base.scale)
    torch.testing.assert_close(states, caches, atol=0.0, rtol=0.0)


def test_substep_order_and_mean():
    raw = torch.arange(3 * 60 * 2).reshape(3, 60, 2).float()
    grouped = raw.reshape(3, 15, 4, 2)
    torch.testing.assert_close(regroup(raw, "ordered"), raw)
    torch.testing.assert_close(regroup(raw, "reversed"), grouped.flip(2).reshape_as(raw))
    mean = regroup(raw, "mean")
    torch.testing.assert_close(
        mean, grouped.mean(2, keepdim=True).expand_as(grouped).reshape_as(raw)
    )
    torch.testing.assert_close(regroup(raw.flip(1), "mean").flip(1), mean)


def test_shuffle_is_a_permutation_with_no_tick_mixing():
    raw = torch.arange(2 * 200 * 3).reshape(2, 200, 3).float()
    xs = regroup(raw, "shuffled")
    rows = xs.reshape(2, 50, 4, 3)
    torch.testing.assert_close(rows.sort(dim=2).values.reshape_as(raw), raw)
    torch.testing.assert_close(rows[0] - raw[0, 0], rows[1] - raw[1, 0])
    torch.testing.assert_close(
        rows[:, :, :, 1] - rows[:, :, :, 0], torch.ones_like(rows[:, :, :, 0])
    )
    assert (xs != raw).float().mean() > 0.5
    assert len(rows[0, :, :, 0].remainder(12).unique(dim=0)) > 10
    torch.manual_seed(112)
    torch.testing.assert_close(xs, regroup(raw, "shuffled"))
    torch.testing.assert_close(xs[:, 28:], regroup(raw[:, 28:], "shuffled", offset=7))


def test_training_shuffle_generator_isolated_and_per_example():
    raw = torch.arange(4 * 24).float().reshape(1, -1, 1).expand(3, -1, -1)
    g = torch.Generator().manual_seed(2713)
    original = torch.random.get_rng_state()
    a = regroup(raw, "shuffled", generator=g)
    b = regroup(raw, "shuffled", generator=g)
    assert not torch.equal(a, b)
    assert not torch.equal(a[0], a[1])
    assert torch.equal(original, torch.random.get_rng_state())
    g.manual_seed(2713)
    torch.testing.assert_close(a, regroup(raw, "shuffled", generator=g))


@pytest.mark.parametrize("condition", ["ordered", "mean", "shuffled", "reversed"])
def test_cached_and_uncached_are_equivalent(pair, condition):
    model, frames = pair
    model.eval()
    state = None
    outputs = []
    for block in torch.split(frames, [8, 4, 12, 12], dim=1):
        h, state = model.encode(block, state, condition=condition)
        outputs.append(h)
    assert state.offset == 9
    assert len(state.base) == 3 and len(state.detail.layers) == 2
    assert [a.shape[-1] for a in state.detail.frames] == [2, 4, 8]
    all_outputs, whole_state = model.encode(frames, condition=condition)
    assert all_outputs.shape == (2, 9, 24)
    torch.testing.assert_close(torch.cat(outputs, dim=1), all_outputs, atol=3e-6, rtol=3e-5)
    assert state.condition == whole_state.condition == condition
    torch.testing.assert_close(state[:3], whole_state[:3], atol=3e-6, rtol=3e-5)


def test_no_future_tick_influence_and_restart(pair):
    model, frames = pair
    model.eval()
    before, state = model.encode(frames[:, :12])
    modified = frames.clone()
    modified[:, 12:] = torch.randn_like(modified[:, 12:]) * 100
    for block in (frames, modified):
        joined, _ = model.encode(block)
        torch.testing.assert_close(joined[:, :3], before, atol=2e-6, rtol=2e-5)
    model.encode(modified[:, 12:], state)
    reset, _ = model.encode(frames[:, :12])
    torch.testing.assert_close(before, reset, atol=0, rtol=0)


def test_only_the_branch_receives_gradients(pair):
    model, frames = pair
    model.train()
    assert all(not m.training for m in model.base.modules())
    assert all(not p.requires_grad for p in model.base.parameters())
    assert model.detail.training
    out, _ = model.encode(frames)
    (out * torch.randn_like(out)).mean().backward()
    assert all(p.grad is None for p in model.base.parameters())
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.detail.parameters()
    )
    assert all(p.grad.abs().sum() > 0 for p in model.detail.parameters() if p.ndim > 1)


def test_same_main_path_all_arms(pair):
    model, frames = pair
    model.eval()
    reference, cache = model.encode(frames)
    for variant in ("mean", "shuffled", "reversed"):
        result, state = model.encode(frames, condition=variant)
        torch.testing.assert_close(state.base, cache.base, atol=0, rtol=0)
        assert (reference - result).abs().max() > 1e-3


def test_bad_context_fails_closed(pair):
    model, frames = pair
    model.eval()
    _, state = model.encode(frames[:, :12])
    for wrong in (
        state._replace(offset=4),
        state._replace(base=state.base[:-1]),
        state._replace(detail=state.detail._replace(layers=state.detail.layers[:-1])),
        state._replace(detail=state.detail._replace(frames=state.detail.frames[:-1])),
    ):
        with pytest.raises(ValueError):
            model.encode(frames[:, 12:], wrong)
    with pytest.raises(ValueError):
        model.encode(frames[:, 12:], state, condition="mean")
    with pytest.raises(ValueError):
        model.encode(frames[:1, 12:], state)


@pytest.mark.parametrize("data", [(1, 0, 6), (1, 27, 6), (2, 8, 4), (2, 4, 4, 6)])
def test_requires_whole_ticks(pair, data):
    model, _ = pair
    with pytest.raises(ValueError):
        model.encode(torch.zeros(data))


def test_invalid_condition_and_bad_spec(pair):
    model, frames = pair
    with pytest.raises(ValueError):
        model.encode(frames, condition="no_order")
    for kw in (
        {"taps": (4, 4, 12)},
        {"taps": (4, 12, 8)},
        {"width": 383},
        {"substep": 0},
        {"dilations": (1, 0, 4)},
        {"layers": 0},
        {"features": 0},
        {"heads": 0},
    ):
        with pytest.raises(ValueError):
            DetailConfig(**kw)
    with pytest.raises(ValueError):
        FrameResolution(model.base, DetailBranch(DetailConfig(base_width=24, features=6)))


def test_registered_default_parameter_range():
    branch = DetailBranch(DetailConfig())
    assert 6_000_000 < sum(p.numel() for p in branch.parameters()) < 8_000_000
