import copy
import itertools
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from adaptive_s2s.resolution import DetailConfig, frozen_taps
from adaptive_s2s.resolution_loss import (
    ResolutionStudent,
    Targets,
    channel_stats,
    normalize_targets,
    predictions_loss,
)
from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect
from scripts import v6_resolution_gpu as runner


@pytest.fixture()
def config():
    p = json.loads(Path("experiments/encoder_v6/resolution_plan.json").read_bytes())
    p["baseline"].update(features=6, width=24, taps=[1, 2, 3])
    p["design"].update(width=24, substep=6, heads=3, layers=2, hidden=24)
    p["optimizer"].update(epochs=2, batch=4, subset=7)
    p["source"]["windows"] = 9
    return p


def tensors(seed=451):
    g = torch.Generator().manual_seed(seed)
    return {
        "x": torch.randint(-127, 128, (9, 7, 4, 6), dtype=torch.int8, generator=g),
        "speech": torch.randint(-22, 51, (9, 7, 96), dtype=torch.int8, generator=g),
        "mid": torch.randint(-30, 72, (9, 7, 96), dtype=torch.int8, generator=g),
        "final": torch.randn(9, 768, generator=g).half(),
    }


def base():
    torch.manual_seed(742)
    return (
        StreamingAffect(EncoderConfig(features=6, width=24, heads=3, layers=3))
        .eval()
        .requires_grad_(False)
    )


def test_channel_statistics_are_train_only_and_weighted_by_tick():
    batch = tensors()
    i = torch.tensor([3, 2, 5])
    batch["mid"][:, :, 0] = 7
    cs = channel_stats(batch, i)
    z = normalize_targets(batch, i, cs)
    assert isinstance(z, Targets)
    for name, actual in zip(("speech", "mid", "final"), z, strict=True):
        raw = batch[name][i].float()
        x = raw.reshape(-1, raw.shape[-1])
        expected = (raw - x.mean(0)) / x.std(0, correction=0).clamp_min(1e-5)
        torch.testing.assert_close(actual, expected, atol=5e-6, rtol=1e-5)
        assert torch.isfinite(actual).all()
    assert z.mid[..., 0].count_nonzero() == 0
    batch["final"][0, :] = 1e4
    torch.testing.assert_close(cs, channel_stats(batch, i))


def test_teacher_lag_and_edge_exclusion(config):
    batch = tensors()
    y = Targets(*(batch[k].float() for k in ("speech", "mid", "final")))

    def aligned(x):
        return torch.cat((torch.randn_like(x[:, :2]), x[:, :-2]), 1)

    out = Targets(aligned(y.speech), aligned(y.mid), y.final.clone())
    loss, terms = predictions_loss(out, y, config["loss"])
    assert terms.shape == (4,)
    assert loss.abs() < 2e-6
    y.mid[:, -2:] = 1000
    y.speech[:, -2:] = -180
    out.mid[:, :2] = 2000
    out.speech[:, :2] = -1000
    assert predictions_loss(out, y, config["loss"])[0].abs() < 2e-6
    assert predictions_loss(y, y, config["loss"])[0] > 0.5


def test_cosine_and_derivative_weights(config):
    a, b = tensors(), tensors(462)
    first, second = (Targets(*(d[k].float() for k in ("speech", "mid", "final"))) for d in (a, b))
    loss, terms = predictions_loss(first, second, config["loss"])

    def cosine(x, y):
        return 1 - (F.normalize(x, dim=-1) * F.normalize(y, dim=-1)).sum(-1).mean()

    x, y = (first.speech[:, 2:], first.mid[:, 2:]), (second.speech[:, :-2], second.mid[:, :-2])
    diff = sum(cosine(p.diff(dim=1), q.diff(dim=1)) for p, q in zip(x, y, strict=True)) / 2
    expected = torch.stack(
        [cosine(x[0], y[0]), cosine(x[1], y[1]), cosine(first.final, second.final), diff]
    )
    torch.testing.assert_close(terms, expected)
    torch.testing.assert_close(loss, expected[:3].sum() + 0.5 * diff)
    for lag in (-1, 6, 7):
        with pytest.raises(ValueError):
            predictions_loss(first, second, config["loss"] | {"lag": lag})


def test_front_end_probe_is_independent_of_base(config):
    model = ResolutionStudent(runner.branch_config(config))
    inputs, _ = frozen_taps(base(), tensors()["x"].float().flatten(1, 2) / 31.75, (1, 2, 3))
    prediction = model(inputs, "ordered")
    assert [x.shape for x in prediction] == [(9, 7, 96), (9, 7, 96), (9, 768)]
    assert not any(k.startswith("base.") for k in model.state_dict())
    for item in prediction:
        assert item.isfinite().all()


def test_schedule_all_examples_once_and_proof(config):
    p = config["optimizer"]
    a = list(runner.epochs(9, p))
    b = list(runner.epochs(9, p))
    assert len(a) == 2 and not np.array_equal(*a)
    for x, y in zip(a, b, strict=True):
        np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(np.sort(x), np.arange(9))
        assert runner.order_digest(x) == runner.order_digest(y) != runner.order_digest(x[::-1])
    rates = [runner.rate(i, 100, p) for i in range(1, 101)]
    assert rates.index(max(rates)) == 7
    assert rates[0] == pytest.approx(p["lr"] / 8)
    assert rates[7] == pytest.approx(p["lr"])
    assert rates[-1] == pytest.approx(0.05 * p["lr"])
    assert all(a > b for a, b in itertools.pairwise(rates[7:]))


def test_tiny_complete_run_exact_reproducibility_and_fixed_base(config):
    encoder = base()
    original = copy.deepcopy(encoder.state_dict())
    data = tensors()
    trace = []

    def record(module, inputs):
        trace.append(tuple(inputs[0].shape))

    handle = encoder.frame.register_forward_pre_hook(record)
    models, receipt = runner.fit(encoder, data, config)
    handle.remove()
    assert len(trace) == 6
    assert receipt["updates"] == 6 and receipt["windows"] == 18
    assert not receipt["backoffs"]
    assert len(receipt["epochs"]) == 2
    assert set(models) == set(config["conditions"])
    assert len({runner.state_digest(m.state_dict()) for m in models.values()}) == 3
    assert all(runner.state_digest(m.state_dict()) != receipt["initial"] for m in models.values())
    torch.testing.assert_close(encoder.state_dict(), original, atol=0, rtol=0)
    assert all(t.grad is None for t in encoder.parameters())
    again, audit = runner.fit(encoder, data, config)
    for mode in models:
        torch.testing.assert_close(
            again[mode].state_dict(), models[mode].state_dict(), atol=0, rtol=0
        )
    assert audit["epochs"] == receipt["epochs"]
    assert all(len(v["loss"]) == 3 for v in receipt["epochs"])


def test_equal_inputs_get_identical_updates_despite_dropout(config):
    data = tensors()
    data["x"].copy_(data["x"][:, :, :1].clone().expand_as(data["x"]))
    models, _ = runner.fit(base(), data, config)
    assert len({runner.state_digest(m.state_dict()) for m in models.values()}) == 1


@pytest.mark.parametrize("field", ["x", "speech", "mid", "final"])
def test_nonconforming_window_count_fails_before_update(config, field):
    data = tensors()
    data[field] = data[field][1:]
    with pytest.raises(ValueError):
        runner.fit(base(), data, config)


def test_one_arm_invalid_grad_stops_whole_step(config, monkeypatch):
    source = runner.ResolutionStudent.forward
    updates = []

    def invalid(self, inputs, condition, *args, **kw):
        result = source(self, inputs, condition, *args, **kw)
        if condition == "shuffled":
            result.mid.register_hook(lambda g: torch.full_like(g, float("inf")))
        return result

    monkeypatch.setattr(runner.ResolutionStudent, "forward", invalid)
    monkeypatch.setattr(torch.optim.AdamW, "step", lambda *args: updates.append(1))
    with pytest.raises(FloatingPointError):
        runner.fit(base(), tensors(), config)
    assert not updates


def test_scaled_retry_preserves_randomness_and_batch_identity(config, monkeypatch):
    original = runner.ResolutionStudent.forward
    calls = []

    def perturb(self, inputs, condition, *args, **kw):
        out = original(self, inputs, condition, *args, **kw)
        calls.append((condition, out.speech.detach().clone()))
        if len(calls) == 3:
            out.final.register_hook(lambda g: torch.full_like(g, float("inf")))
        return out

    monkeypatch.setattr(runner.ResolutionStudent, "forward", perturb)
    models, proof = runner.fit(base(), tensors(), config, amp=False, initial_scale=256)
    assert proof["backoffs"] == [1] and len(calls) == 21
    for first, second in zip(calls[:3], calls[3:6], strict=True):
        assert first[0] == second[0]
        torch.testing.assert_close(first[1], second[1], atol=0, rtol=0)
    assert len(models) == 3


def test_unchanged_protocol_dimensions_and_shards():
    plan = json.loads(Path("experiments/encoder_v6/resolution_plan.json").read_bytes())
    assert runner.branch_config(plan) == DetailConfig()
    assert plan["source"]["windows"] == 163567
    assert plan["source"]["shards"] == 99
