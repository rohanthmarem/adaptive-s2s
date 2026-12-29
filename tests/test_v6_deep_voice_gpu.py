from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from adaptive_s2s import gated_wave as wave
from scripts import v6_deep_voice_gpu as gpu
from scripts.v6_rav_ratings_data import committed


def toy():
    torch.manual_seed(221)
    shape = wave.Geometry(
        stem=4,
        width=8,
        heads=2,
        groups=2,
        kernel=6,
        distance=20,
        buckets=8,
        rank=2,
        taps=(1, 2, 3, 4),
    )
    teacher = wave.GatedContext(shape).requires_grad_(False).eval()
    prior = wave.convert(
        wave.GatedContext(replace(shape, taps=(1, 2))).requires_grad_(False).eval()
    )
    weights = {k: v.detach().clone() for k, v in prior.named_parameters() if v.requires_grad}
    counts = [4, 8, 12, 4, 12, 8, 12, 8, 4, 4]
    samples = [torch.randn(t, 4).half() for t in counts]
    cfg = committed(Path("experiments/encoder_v6/deep_voice_plan.json"))["training"]
    cfg.update(epochs=2, batch=4, pair_batches=2)
    y = np.array([0, 1, 2, 3, 4, 5, 7, 0, 4, 4])
    widths = np.array([6, 6, 6, 6, 6, 6, 8, 8, 6, 8])
    order = np.array(
        [[[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]], [[7, 6], [5, 2], [3, 0], [1, 4], [8, 9]]]
    )
    return teacher, weights, samples, cfg, {"labels": y, "widths": widths, "order": order}


def test_pair_order_blocks_and_singletons():
    _, _, samples, cfg, plan = toy()
    counts = np.array(list(map(len, samples)))
    two = gpu.batches(plan["order"][0], counts, cfg, 0)
    assert len(two) == 3
    assert [flag for _, flag in two] == [True, True, False]
    assert np.array_equal(two[-1][0], [8, 9])
    order = np.concatenate([ids for ids, _ in two])
    assert set(map(tuple, order.reshape(-1, 2))) == set(map(tuple, plan["order"][0]))
    again = gpu.batches(plan["order"][0], counts, cfg, 0)
    np.testing.assert_array_equal(order, np.concatenate([ids for ids, _ in again]))


@pytest.mark.parametrize(
    "change",
    [
        "unknown",
        "dtype",
        "extra",
        "permutation",
        "epoch",
        "pair",
        "width",
        "class",
        "size",
        "tokens",
    ],
)
def test_reject_incomplete_or_unclean_study(change):
    _, _, samples, cfg, plan = toy()
    if change == "unknown":
        cfg["arms"][2] = "quiet"
    elif change == "dtype":
        plan["labels"] = plan["labels"].astype(np.int32)
    elif change == "extra":
        plan["speaker"] = plan["widths"]
    elif change == "permutation":
        plan["order"][0, 0, 1] = 2
    elif change == "epoch":
        plan["order"] = plan["order"][:1]
    elif change == "pair":
        plan["labels"][0] = 1
    elif change == "width":
        plan["widths"][1] = 8
    elif change == "class":
        plan["labels"][-1] = 10
    elif change == "size":
        samples.pop()
    else:
        samples[0] = samples[0][:2]
    with pytest.raises(ValueError):
        gpu.validate(samples, cfg, plan)


def test_optimization_reload_and_frozen_prefix(tmp_path):
    teacher, base, samples, cfg, plan = toy()
    start = {k: p.detach().clone() for k, p in teacher.named_parameters()}
    copies = {k: v.clone() for k, v in base.items()}
    payload, report = gpu.fit(teacher, base, samples, cfg, plan)
    assert all(torch.equal(p, start[k]) and p.grad is None for k, p in teacher.named_parameters())
    assert all(torch.equal(base[k], v) for k, v in copies.items())
    assert set(payload) == set(report) == {"pair", "acted", "aligned"}
    for name, item in report.items():
        assert (
            item["updates"] == 6
            and item["examples"] == 20
            and item["paired_groups"] == 8
            and item["backoffs"] == 0
        )
        assert len(item["loss"]) == 2 and np.isfinite(item["loss"]).all()
        assert all(k.startswith(("blocks.2.", "blocks.3.")) for k in payload[name])
        assert all(
            torch.isfinite(v).all() and v.dtype == torch.float32 for v in payload[name].values()
        )
    assert len({item["initial"] for item in report.values()}) == 1
    assert len({item["final"] for item in report.values()}) == 3
    assert len({item["exposure"] for item in report.values()}) == 1
    again, stats = gpu.fit(teacher, base, samples, cfg, plan)
    for key, values in payload.items():
        assert report[key]["loss"] == stats[key]["loss"]
        assert all(torch.equal(v, again[key][k]) for k, v in values.items())
    checks = gpu.seal(tmp_path, teacher, base, samples, payload)
    assert set(checks) == set(report)
    for key, item in checks.items():
        assert item["replay"] == "all_taps_equal"
        assert item["sha"] == gpu.digest(tmp_path / f"{key}.pt")
    with pytest.raises(FileExistsError):
        gpu.seal(tmp_path, teacher, base, samples, payload)
