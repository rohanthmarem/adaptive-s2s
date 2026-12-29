from dataclasses import replace

import pytest
import torch

from adaptive_s2s import gated_wave as wave
from adaptive_s2s import voice_directions as directions
from adaptive_s2s.gated_stream import DEFAULT_LAYERS, SelectedContext
from adaptive_s2s.turn_kv import TurnKV, cached_selection, kv_bytes

TINY = wave.Geometry(stem=12, width=16, heads=2, groups=4, kernel=8, taps=(1, 2, 3), rank=2)


def trunk(shape=TINY, *, causal=True):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(2100 + shape.depth)
        model = wave.GatedContext(shape, causal=causal).requires_grad_(False).eval()
        scale = torch.linspace(0.4, 1.7, shape.heads).view(1, shape.heads, 1, 1)
        for block in model.blocks:
            block.gate_scale.copy_(scale)
        return model


def frames(shape, ticks, seed=392):
    return torch.randn(1, 4 * ticks, shape.stem, generator=torch.Generator().manual_seed(seed))


@pytest.fixture(scope="module", params=("gated", "pair"), ids=("297M", "398M"))
def selector(request):
    taps = directions.TAPS if request.param == "pair" else wave.Geometry().taps
    shape = replace(TINY, stem=512, taps=taps, buckets=16, distance=12)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.default_generator.manual_seed(8200 + shape.depth)
        adapted = wave.convert(trunk(shape, causal=False))
        for block in adapted.blocks:
            for name in block.projections:
                getattr(block, name).up.weight.normal_(std=0.01)
        model = wave.merge(adapted)
    if request.param == "pair":
        return directions.Selection(model).eval()
    return SelectedContext(model, DEFAULT_LAYERS).eval()


def same_outputs(left, right):
    for actual, target in zip(left, right, strict=True):
        assert actual.dtype == target.dtype == torch.float32
        assert torch.equal(actual, target)


def same_history(left, right):
    assert left.offset == right.offset
    assert torch.equal(left.tail, right.tail)
    for actual, target in zip(left.layers, right.layers, strict=True):
        same_outputs(actual, target)


@torch.inference_mode()
def test_all_raw_taps_on_a_single_strided_tick(selector):
    source = selector.trunk
    cached = TurnKV(source, max_ticks=1)
    tick = frames(source.shape, 2)[:, ::2]
    assert not tick.is_contiguous()
    target, reference = source.step(tick)
    actual, state = cached.step(tick)
    assert len(actual) == len(source.shape.taps)
    same_outputs(actual, target)
    same_history(cached.snapshot(state), reference)


@torch.inference_mode()
def test_exact_selected_frames_history_and_poisoned_unused_capacity(selector):
    cached = cached_selection(selector, max_ticks=10)
    assert type(cached) is type(selector)
    assert cached.layers == selector.layers
    assert cached.trunk.state_dict().keys() == selector.trunk.state_dict().keys()
    assert all(a is b for a, b in zip(cached.parameters(), selector.parameters(), strict=True))
    state = cached.trunk.begin(7)
    slots = state._lease.layers
    assert slots[0][0].untyped_storage().nbytes() == kv_bytes(selector.shape, 7)
    for pair in slots:
        for tensor in pair:
            tensor.fill_(torch.nan)
    features = frames(selector.shape, 7)
    original = features.clone()
    stock = None
    for tick in features.split(4, dim=1):
        expected, stock = selector.step(tick, stock)
        previous = state
        actual, state = cached.step(tick, state)
        same_outputs(actual, expected)
        same_history(cached.trunk.snapshot(state), stock)
        assert not previous._lease.layers
        assert state._lease.layers is slots
        for pair in slots:
            for tensor in pair:
                assert torch.isnan(tensor[:, :, state.offset :]).all()
    assert torch.equal(features, original)
    assert state.offset == 28
    cached.trunk.cancel(state)
    assert not state._lease.layers and state._lease.tail is None


@torch.inference_mode()
def test_tick_boundaries_and_future_independence(selector):
    cached = cached_selection(selector, max_ticks=5)
    samples = frames(selector.shape, 5)
    altered = samples.clone()
    altered[:, 8:] = 900

    def stream(source, sizes):
        state = None
        outputs = []
        for chunk in source.split(sizes, dim=1):
            for tick in chunk.split(4, dim=1):
                output, state = cached.step(tick, state)
                outputs.append(output)
        return outputs

    original = stream(samples, (4, 8, 8))
    split = stream(samples, (12, 8))
    for left, right in zip(original, split, strict=True):
        same_outputs(left, right)
    changed_future = stream(altered, (8, 12))
    for i in (0, 1):
        same_outputs(original[i], changed_future[i])
    full = selector(samples)
    future = cached(altered)
    for left, right in zip(full, future, strict=True):
        assert torch.equal(left[:, :8], right[:, :8])
    first = samples[:, :4]
    changed = first.clone()
    changed[:, 3] = 0
    before = original[0]
    after, _ = cached.step(changed)
    assert not torch.equal(before[0][:, 0], after[0][:, 0])
    raw, _ = selector.trunk.step(first.half().float())
    same_outputs(before, selector.select(raw))
    if selector.layers[-1] == 24:
        assert torch.equal(before[-1], directions.direction(raw[-1]))
    else:
        assert torch.equal(before[-1], raw[-1])


@torch.inference_mode()
def test_interleaved_turns_and_stale_handles(selector):
    cached = cached_selection(selector, max_ticks=3)
    other = cached_selection(selector, max_ticks=3)
    a, b = [frames(selector.shape, 3, seed).split(4, dim=1) for seed in (2, 3)]
    _, left = cached.step(a[0])
    _, right = cached.step(b[0])
    _, reference = selector.step(b[0])
    assert left._lease.layers[0][0].data_ptr() != right._lease.layers[0][0].data_ptr()
    with pytest.raises(ValueError, match="Foreign"):
        other.step(a[1], left)
    with pytest.raises(ValueError, match="Foreign"):
        cached.step(a[1], reference)
    stale = left
    _, left = cached.step(a[1], left)
    with pytest.raises(ValueError, match="Stale"):
        cached.step(a[2], stale)
    with pytest.raises(ValueError, match="Stale"):
        cached.trunk.cancel(stale)
    cached.trunk.cancel(left)
    with pytest.raises(ValueError, match="Stale"):
        cached.trunk.reset(left)
    for tick in b[1:]:
        expected, reference = selector.step(tick, reference)
        actual, right = cached.step(tick, right)
        same_outputs(actual, expected)
        same_history(cached.trunk.snapshot(right), reference)


@torch.inference_mode()
def test_overflow_is_atomic_and_reset_reuses_allocation(selector):
    cached = cached_selection(selector, max_ticks=4)
    first, second, third = frames(selector.shape, 3).split(4, dim=1)
    start = cached.trunk.begin(2)
    with pytest.raises(ValueError, match="No completed"):
        cached.trunk.snapshot(start)
    _, middle = cached.step(first, start)
    _, full = cached.step(second, middle)
    frozen = cached.trunk.snapshot(full)
    slots = full._lease.layers
    with pytest.raises(ValueError, match="capacity"):
        cached.step(third, full)
    same_history(cached.trunk.snapshot(full), frozen)
    reset = cached.trunk.reset(full)
    assert reset.offset == 0 and reset._lease.layers is slots
    with pytest.raises(ValueError, match="Stale"):
        cached.step(first, full)
    actual, state = cached.step(third, reset)
    expected, stock = selector.step(third)
    same_outputs(actual, expected)
    same_history(cached.trunk.snapshot(state), stock)
    _, one = selector.step(first)
    _, two = selector.step(second, one)
    same_history(frozen, two)


@pytest.mark.parametrize("interrupt", ["middle", "last", "failure"])
@torch.inference_mode()
def test_inflight_revocation_never_publishes_a_partial_prefix(interrupt):
    model = TurnKV(trunk(), max_ticks=2)
    tick = frames(TINY, 1)
    _, cursor = model.step(tick)
    slots = cursor._lease.layers
    slots[0][0][:, :, 4:].fill_(torch.nan)

    def stop(module, args):
        assert torch.isfinite(slots[0][0][:, :, 4:]).all()
        with pytest.raises(ValueError, match="in progress"):
            model.reset(cursor)
        with pytest.raises(ValueError, match="in progress"):
            model.step(tick, cursor)
        if interrupt == "failure":
            raise ArithmeticError("synthetic interruption")
        model.cancel(cursor)

    projection = model.blocks[1 if interrupt == "middle" else -1].q
    error, reason = {
        "failure": (ArithmeticError, "synthetic interruption"),
        "middle": (ValueError, "Cancelled speech tick"),
        "last": (ValueError, "Stale"),
    }[interrupt]
    with projection.register_forward_pre_hook(stop), pytest.raises(error, match=reason):
        model.step(tick, cursor)
    with pytest.raises(ValueError, match="Stale"):
        model.snapshot(cursor)
    assert not cursor._lease.layers and cursor._lease.tail is None


@torch.inference_mode()
def test_all_375_ticks_keep_old_keys_past_the_log_bucket_limit():
    source = trunk()
    cached = TurnKV(source, max_ticks=375)
    assert cached._relative.shape == (TINY.heads, 4, 1500)
    for end in (4, 8, 80, 84, 748, 800, 804, 1496, 1500):
        k = torch.arange(end)
        indices = wave.buckets(k[None] - k[-4:, None], TINY)
        assert torch.equal(cached._relative[:, :, -end:], source.bias(indices).permute(2, 0, 1))
    state = reference = None
    for tick in frames(TINY, 375).split(4, dim=1):
        actual, state = cached.step(tick, state)
        target, reference = source.step(tick, reference)
        same_outputs(actual, target)
    assert state.offset == 1500
    same_history(cached.snapshot(state), reference)


@pytest.mark.parametrize(
    "taps,one,live,replay",
    [
        ((4, 8, 12, 16), 524288, 98041856, 196608000),
        ((8, 16, 20, 24), 786432, 147062784, 294912000),
    ],
)
def test_declared_fp32_trunk_bytes_without_allocating_large_models(taps, one, live, replay):
    shape = wave.Geometry(taps=taps)
    assert [kv_bytes(shape, n) for n in (1, 187, 375)] == [one, live, replay]


@pytest.mark.parametrize("bad", [False, True, 0, -1, 1.5, 376])
def test_invalid_capacity_is_rejected_before_reserving_storage(bad):
    with pytest.raises(ValueError):
        TurnKV(trunk(), max_ticks=bad)


def test_only_complete_finite_single_stream_fp32_ticks():
    model = TurnKV(trunk(), max_ticks=2)
    with pytest.raises(ValueError):
        model.begin(3)
    cursor = model.begin()
    tick = frames(TINY, 1)
    for invalid in (
        None,
        tick[0],
        tick[:, :-1],
        tick[:, :, :-1],
        tick.repeat(2, 1, 1),
        tick.repeat(1, 2, 1),
        tick.double(),
        tick.half(),
        tick * torch.nan,
    ):
        with pytest.raises(ValueError):
            model.step(invalid, cursor)
    _, state = model.step(tick, cursor)
    assert state.offset == 4


def test_reject_wrong_trunk_or_unmerged_adaptation():
    teacher = trunk(causal=False)
    with torch.random.fork_rng(devices=[]):
        unmerged = wave.convert(teacher).eval().requires_grad_(False)
    for bad in (teacher, trunk().train(), trunk().requires_grad_(True), trunk().double(), unmerged):
        with pytest.raises(ValueError, match="merged"):
            TurnKV(bad, max_ticks=1)
    with pytest.raises(ValueError):
        cached_selection(teacher, max_ticks=1)
