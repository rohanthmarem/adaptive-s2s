import json
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
import torch

from adaptive_s2s.chunk_teacher import (
    Geometry,
    OfflineContext,
    convert,
    load_adaptation,
)
from scripts import v6_chunk_gpu as gpu


def design():
    return json.loads(Path("experiments/encoder_v6/chunk_teacher_plan.json").read_bytes())


def toy():
    torch.manual_seed(883)
    return (
        OfflineContext(
            Geometry(width=12, stem=12, heads=3, prefix=2, history=2, kernel=5, groups=3, rank=3)
        )
        .requires_grad_(False)
        .eval()
    )


def test_exact_loss_equal_per_clip_even_when_lengths_differ():
    x = torch.tensor([[[1.0, 0.0]] * 8] * 2)
    y = x.clone()
    y[0, :4] = -x[0, :4]
    y[0, 4:] = 123
    z = x.clone().requires_grad_()
    cfg = design()["adapt"]["terms"]
    lengths = torch.tensor([4, 8])
    assert float(gpu.risk((x, x, x), (y, y, y), lengths, cfg)) == pytest.approx(1)
    err = gpu.risk((z, z, z), (x, y, x), lengths, cfg)
    assert float(err.detach()) == pytest.approx(0.2)
    err.backward()
    assert not z.grad[0, 4:].any()


def test_padding_cannot_affect_loss_or_gradients():
    x = torch.randn(2, 8, 14, requires_grad=True)
    y = torch.randn_like(x)
    cfg = design()["adapt"]["terms"]
    lengths = torch.tensor([4, 8])
    err = gpu.risk((x, x, x), (y, y, y), lengths, cfg)
    err.backward()
    assert not x.grad[0, 4:].any()
    assert x.grad[0, :4].abs().sum() > 0
    y[0, 4:] *= -100
    assert torch.equal(err, gpu.risk((x, x, x), (y, y, y), lengths, cfg))


def test_bucketed_batch_partition_exact_regardless_of_tail_and_repeated_lengths():
    lengths = np.arange(927) % 32 * 4 + 4
    order = gpu.buckets(lengths, 20, 51)
    assert sorted(np.concatenate(order).tolist()) == list(range(len(lengths)))
    assert sorted(map(len, order)) == [7] + [20] * 46
    assert [x.tolist() for x in order] == [x.tolist() for x in gpu.buckets(lengths, 20, 51)]
    assert not np.array_equal(np.concatenate(order), np.concatenate(gpu.buckets(lengths, 20, 52)))
    assert max(np.ptp(lengths[group]) for group in order) < 48


def test_mask_preserves_first_tick_and_shared_teacher_input():
    x = torch.ones(3, 24, 512)
    assert torch.equal(gpu.occlude(x, 0), x)
    muted = gpu.occlude(x, 1)
    assert (muted[:, :4] == 1).all() and not muted[:, 4:].any()
    assert (x == 1).all()
    partial = gpu.occlude(x, 0.5).reshape(3, 6, -1)
    assert (partial.amin(2) == partial.amax(2)).all()


def test_rate_starts_warm_reaches_target_and_ends_at_floor():
    cfg = design()["adapt"]
    lr = [gpu.rate(i, 100, cfg) for i in range(1, 101)]
    assert lr[0] == pytest.approx(cfg["lr"] / 8)
    assert lr[7] == max(lr) == pytest.approx(cfg["lr"])
    assert lr[-1] == pytest.approx(cfg["lr"] * 0.1)
    assert all(a > b for a, b in pairwise(lr[7:]))


def test_known_shape_pack_and_nonmonotonic_group_retrieval(tmp_path):
    sizes = np.array([4, 12, 8])
    x = np.arange(24 * 512).reshape(24, 512).astype(np.float16)
    file = tmp_path / "only.npz"
    np.savez(file, lengths=sizes, frames=x)
    samples = gpu.read_pack(file)
    z, counts = gpu.batch(samples, [2, 0], torch.device("cpu"))
    np.testing.assert_array_equal(counts, [8, 4])
    assert z.dtype == torch.float32
    assert z.shape == (2, 8, 512)
    np.testing.assert_array_equal(z[0], x[-8:])
    np.testing.assert_array_equal(z[1, :4], x[:4])
    assert not z[1, 4:].any()


@pytest.mark.parametrize(
    "fault",
    ["label", "bad", "dtype", "extra", "fraction", "negative", "empty", "missing", "too_long"],
)
def test_reject_unknown_channels_nan_oversize_and_truncated_packs(tmp_path, fault):
    data = {"lengths": np.array([4, 8]), "frames": np.ones((12, 512), np.float16)}
    if fault == "label":
        data["y"] = np.ones(2)
    elif fault == "bad":
        data["frames"][3] = np.nan
    elif fault == "dtype":
        data["frames"] = data["frames"].astype(np.float32)
    elif fault == "extra":
        data["frames"] = np.ones((12, 513), np.float16)
    elif fault == "fraction":
        data["lengths"] = np.array([6, 6])
    elif fault == "negative":
        data["lengths"] = np.array([-4, 16])
    elif fault == "empty":
        data["lengths"] = np.array([0, 12])
    elif fault == "missing":
        data["lengths"] = np.array([4, 12])
    else:
        data["lengths"] = np.array([260])
        data["frames"] = np.ones((260, 512), np.float16)
    file = tmp_path / "bad.npz"
    np.savez(file, **data)
    with pytest.raises(ValueError):
        gpu.read_pack(file)


def test_end_to_end_replay_uses_same_synthetic_examples_and_preserves_teacher():
    reference = toy()
    before = {k: v.clone() for k, v in reference.state_dict().items()}
    samples = [torch.randn(n, 12).half() for n in (8, 12, 16, 4, 20)]
    cfg = design()["adapt"] | {"epochs": 2, "batch": 2}
    x, lengths = gpu.batch(samples, [0, 2, 3], torch.device("cpu"))
    state = convert(reference).eval()
    prior = gpu.risk(state(x, lengths), reference(x, lengths), lengths, cfg["terms"])
    model, stats = gpu.fit(reference, samples, cfg)
    assert torch.isfinite(prior)
    assert stats["updates"] == 6 and stats["examples"] == 10
    assert len(stats["loss"]) == 2
    assert any(
        not torch.equal(model.state_dict()[k], v)
        for k, v in state.state_dict().items()
        if "up.weight" in k
    )
    assert all(torch.equal(reference.state_dict()[k], v) for k, v in before.items())
    again, copy = gpu.fit(reference, samples, cfg)
    assert copy["loss"] == stats["loss"]
    assert all(torch.equal(model.state_dict()[k], v) for k, v in again.state_dict().items())
    restored = convert(reference)
    load_adaptation(restored, model.adaptation())
    assert torch.equal(restored(x, lengths)[-1], model(x, lengths)[-1])
