import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from adaptive_s2s import gated_wave as wave
from scripts import v6_gated_gpu as gpu


@pytest.fixture
def cfg():
    values = json.loads(Path("experiments/encoder_v6/wf_plan.json").read_bytes())["training"]
    return {**values, "batch": 3, "epochs": 2}


@pytest.fixture
def teacher():
    torch.manual_seed(192)
    geometry = wave.Geometry(
        stem=8,
        width=16,
        heads=4,
        groups=2,
        kernel=8,
        buckets=8,
        distance=32,
        taps=(1, 2, 3, 4),
        rank=2,
    )
    return wave.GatedContext(geometry).eval().requires_grad_(False)


def test_temporal_and_pooled_cosine_ignore_padded_axes(cfg):
    n = torch.tensor([4, 8])
    targets = [torch.randn(2, 8, 16) for _ in range(4)]
    padded = [y.clone() for y in targets]
    for y in padded:
        y[0, 4:] = 1e5
    assert abs(float(gpu.risk(targets, padded, n, cfg))) < 1e-6
    for i in range(4):
        changed = list(padded)
        changed[i] = -padded[i]
        expected = 2 * (cfg["weights"][i] + cfg["pool_weights"][i])
        assert float(gpu.risk(targets, changed, n, cfg)) == pytest.approx(expected, abs=2e-6)
    changed = [x.clone() for x in padded]
    for x in changed:
        x[0, :4] = -x[0, :4]
    assert float(gpu.risk(targets, changed, n, cfg)) == pytest.approx(1, abs=1e-6)
    for incomplete in [[], targets[:-1]]:
        with pytest.raises(ValueError):
            gpu.risk(incomplete, padded, n, cfg)


def test_position_target_excludes_padding_and_centers_the_teacher(teacher):
    x = torch.randn(2, 12, 8)
    changed = x.clone()
    changed[0, 4:] = torch.randn(8, 8) * 100
    lengths = torch.tensor([4, 12])
    student = wave.convert(teacher)
    y = gpu.positions(teacher, x, lengths)
    assert torch.equal(y, gpu.positions(teacher, changed, lengths))
    assert torch.allclose(y[0, :4], gpu.positions(teacher, x[:1, :4], lengths[:1])[0], atol=1e-6)
    assert y[0, 4:].abs().sum() == 0
    causal = gpu.positions(student, x, lengths)
    source = x.clone()
    source[:, 5:] = torch.randn_like(source[:, 5:])
    assert torch.equal(gpu.positions(student, source, lengths)[:, :5], causal[:, :5])
    assert not torch.equal(gpu.positions(teacher, source, lengths)[:, :5], y[:, :5])
    loss = gpu.position_mse(causal, y, lengths)
    expected = sum((causal[i, :k] - y[i, :k]).square().mean() for i, k in enumerate(lengths)) / 2
    assert torch.allclose(loss, expected)
    loss.backward()
    assert student.position.weight.grad.abs().max() > 0


def test_full_fit_commits_every_example_and_frozen_teacher_is_unchanged(teacher, cfg, tmp_path):
    before = copy.deepcopy(teacher.state_dict())
    samples = [torch.randn(4 * n, 8) for n in (1, 2, 3, 4, 3, 5, 4)]
    model, metrics = gpu.fit(teacher, samples, cfg)
    assert metrics["position"]["updates"] == 3 and metrics["position"]["examples"] == 7
    assert metrics["full"]["updates"] == 6 and metrics["full"]["examples"] == 14
    assert metrics["full"]["backoffs"] == 0
    assert np.isfinite(metrics["full"]["loss"]).all()
    for key, p in teacher.state_dict().items():
        assert torch.equal(p, before[key])
    adapter = gpu.weights(model)
    assert sum(t.numel() for t in adapter.values()) == metrics["parameters"]
    assert len([k for k in adapter if k.endswith(".up.weight")]) == 24
    assert all(t.abs().sum() > 0 for k, t in adapter.items() if k.endswith(".up.weight"))
    assert not torch.equal(model.position.weight, teacher.position.weight[:, :, :5])
    path = tmp_path / "adapter.pt"
    torch.save(adapter, path)
    gpu.replay(path, teacher, model, samples)
    another, second = gpu.fit(teacher, samples, cfg)
    assert second == metrics
    assert all(torch.equal(t, gpu.weights(another)[k]) for k, t in adapter.items())
    adapter["blocks.0.q.up.weight"].fill_(0.0)
    torch.save(adapter, path)
    with pytest.raises(ValueError):
        gpu.replay(path, teacher, model, samples)


def test_no_partial_state_on_invalid_loss(teacher, cfg):
    with pytest.raises(FloatingPointError):
        gpu.fit(teacher, [torch.full((12, 8), float("nan"))], cfg)


def test_reject_invalid_corpus_or_worker_before_read(tmp_path):
    key = "a" * 32
    spec = {"job": key, "n": 1, "frames": 4, "files": {}, "shards": ["features_000.npz"]}
    for names in ([], ["../features_000.npz"], ["features_000.npz"]):
        (tmp_path / "request.json").write_text(json.dumps({**spec, "shards": names}))
        with pytest.raises(ValueError):
            gpu.read(tmp_path, key)
