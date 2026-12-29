import copy

import pytest
import torch
from torch.nn import functional as F

from adaptive_s2s import gated_wave as wave
from scripts import v6_deep_voice_check as original
from scripts import v6_deep_voice_fidelity as proof


def sample():
    torch.manual_seed(278)
    geometry = wave.Geometry(
        stem=6,
        width=12,
        heads=3,
        groups=3,
        kernel=8,
        buckets=12,
        distance=16,
        taps=(1, 2, 3, 4),
        rank=3,
    )
    teacher = wave.GatedContext(geometry).eval().requires_grad_(False)
    ref = wave.convert(teacher)
    weights = {k: t.detach().clone() + 0.0001 for k, t in ref.named_parameters() if t.requires_grad}
    base = {k: v for k, v in weights.items() if not k.startswith(("blocks.2.", "blocks.3."))}
    high = {k: v for k, v in weights.items() if k not in base}
    return teacher, base, high, torch.randn(2, 16, 6)


def test_fp32_reports_original_errors_without_reclassifying_last_layer():
    teacher, base, high, x = sample()
    expected = original.compare(teacher, base, high, x, 0.003)
    result = proof.compare(teacher, base, high, x)
    assert result["raw"] == expected
    assert result["raw_pass"]
    assert set(result["output"]) == set(expected)
    for k in ("split", "reader", "future", "reset", "low"):
        assert not any(result["output"][k])
    assert all(t.dtype == torch.float32 for t in teacher.state_dict().values())


def test_double_independent_check_preserves_teacher_and_lower_weights():
    teacher, base, high, x = sample()
    before = {k: t.clone() for k, t in teacher.state_dict().items()}
    reference = proof.compare(teacher, base, high, x.double())
    assert all(max(v) < 1e-10 for v in reference["raw"].values())
    assert reference["raw_pass"]
    assert all(
        t.dtype == torch.float32 and torch.equal(t, before[k])
        for k, t in teacher.state_dict().items()
    )
    assert all(v.dtype == torch.float32 for v in (*base.values(), *high.values()))
    assert (
        original.compare(teacher, base, high, x, 0.003)
        == proof.compare(teacher, base, high, x)["raw"]
    )


def pair():
    ref = [torch.full((2, 4, 12), 100.0) for _ in range(4)]
    return ref, [t.clone() for t in ref]


def test_raw_failure_kept_when_directional_threshold_passes():
    a, b = pair()
    b[3][:, :, 0] += 0.04
    r = proof.metrics("merged", a, b)
    assert r["raw"][-1] > 0.003 and r["output"][-1] < 0.003 and r["angle"][-1] < 0.003
    with pytest.raises(ValueError):
        proof.metrics("merged", [x.double() for x in a], [x.double() for x in b])


@pytest.mark.parametrize(
    "issue",
    [
        "scale",
        "direction",
        "early",
        "nonfinite",
        "leak",
        "empty",
        "taps",
        "dtype",
        "unit",
        "reset",
        "padded",
    ],
)
def test_gate_cannot_be_bypassed_by_normalization_or_fewer_outputs(issue, monkeypatch):
    a, b = pair()
    method = "stream"
    if issue == "scale":
        b[-1] *= 1.05
    elif issue == "direction":
        b[-1][:, :, 0] += 5
    elif issue == "early":
        b[-2][:, :, 0] += 0.004
    elif issue == "nonfinite":
        a[0][0, 0, 0] = float("nan")
    elif issue == "leak":
        method = "future"
        b[-1] += 0.001
    elif issue == "empty":
        b[0] = torch.empty(2, 0, 12)
    elif issue == "taps":
        a.pop()
        b.pop()
    elif issue == "dtype":
        a[-1] = a[-1].half()
    elif issue == "unit":
        monkeypatch.setattr(proof.vectors, "direction", lambda t: F.normalize(t, dim=-1) * 0.5)
    elif issue == "reset":
        method = "reset"
        b[0][0, 0, 0] += 0.0001
    else:
        method = "padding"
        b[-1] += 1
    with pytest.raises(ValueError):
        proof.metrics(method, a, b)


def test_largest_single_frame_not_averaged_away():
    a, b = pair()
    b[-1][0, 1] *= 1.0034
    assert torch.linalg.vector_norm(b[-1] - a[-1]) / a[-1].norm() < 0.003
    with pytest.raises(ValueError):
        proof.metrics("prefix", a, b)


def test_contract_and_finite_evidence_guard():
    plan = proof.protocol()
    assert plan["views"]["unit"] == [20, 24]
    assert plan["views"]["lower"] == [8, 16]
    teacher, base, high, x = sample()
    report = proof.compare(teacher, base, high, x)
    proof.validate(report, torch.float32)
    for k in ("missing", "raw_pass", "overflow", "not_exact", "axis", "nans", "negative"):
        edited = copy.deepcopy(report)
        if k == "missing":
            del edited["output"]["reader"]
        elif k == "raw_pass":
            edited["raw_pass"] = False
        elif k == "overflow":
            edited["relative"]["merged"][3] = 0.004
        elif k == "not_exact":
            edited["raw"]["reset"][0] = 1e-11
        elif k == "axis":
            edited["angle"]["stream"] = []
        elif k == "nans":
            edited["output"]["prefix"][2] = float("nan")
        else:
            edited["raw"]["stream"][3] = -0.01
        with pytest.raises(ValueError):
            proof.validate(edited, torch.float32)


@pytest.mark.parametrize("bad", ["tick", "train", "dtype", "missing", "zero", "nan"])
def test_stale_or_unusable_reader_rejected(bad):
    teacher, base, high, x = sample()
    if bad == "tick":
        x = x[:, :7]
    elif bad == "train":
        teacher.train()
    elif bad == "dtype":
        x = x.half()
    elif bad == "missing":
        high.pop(next(iter(high)))
    elif bad == "zero":
        next(v for k, v in high.items() if k.endswith("up.weight")).zero_()
    else:
        next(iter(high.values())).fill_(float("nan"))
    with pytest.raises(ValueError):
        proof.compare(teacher, base, high, x)
