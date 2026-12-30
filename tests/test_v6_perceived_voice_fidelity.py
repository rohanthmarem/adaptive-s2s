import copy

import pytest
import torch
from test_v6_deep_voice_fidelity import sample

from scripts import v6_perceived_voice_fidelity as gate


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_tiny_replay_at_every_depth(dtype):
    teacher, base, high, x = sample()
    original = gate.job.gpu.old.fingerprint(teacher.state_dict())
    result = gate.replay(teacher, base, {k: high for k in gate.ARMS}, x.to(dtype))
    assert gate.job.gpu.old.fingerprint(teacher.state_dict()) == original
    assert set(result) == set(gate.ARMS)
    assert len({str(r) for r in result.values()}) == 1
    for report in result.values():
        assert report["raw_pass"]
        assert max(report["relative"]["stream"]) < 0.003
        for method in gate.numeric.EXACT:
            assert not any(report["raw"][method])
    with pytest.raises(ValueError):
        gate.replay(teacher, base, {"contrast": high}, x.to(dtype))


def receipt():
    teacher, base, high, x = sample()
    report = gate.numeric.compare(teacher, base, high, x)
    return {
        "sources": {"one": "f" * 64},
        "fit": "d" * 64,
        "precision": "torch.float32",
        "signals": [2, 15360],
        "prefix": "b" * 64,
        "prior": "c" * 64,
        "tolerance": 0.003,
        "reports": {name: copy.deepcopy(report) for name in gate.ARMS},
    }


def check(info):
    gate.validate(info, torch.float32, {"one": "f" * 64}, "d" * 64, "b" * 64, "c" * 64)


@pytest.mark.parametrize(
    "field,wrong",
    [
        ("fit", "0" * 64),
        ("prefix", "d" * 64),
        ("sources", {}),
        ("signals", [2, 15359]),
        ("prior", None),
        ("precision", "torch.float64"),
        ("tolerance", 0.03),
        ("reports", {}),
        ("extra", 3),
    ],
)
def test_receipt_rejects_changed_sources_and_partial_arms(field, wrong):
    info = receipt()
    check(info)
    with pytest.raises(ValueError):
        check(info | {field: wrong})


def test_bad_upper_tap_stays_visible_and_is_not_promoted_to_raw_success():
    info = receipt()
    r = info["reports"]["contrast"]
    r["raw"]["merged"][-1] = 0.005
    with pytest.raises(ValueError):
        check(info)
    r["raw_pass"] = False
    check(info)
    r["angle"]["merged"][-1] = 0.0031
    with pytest.raises(ValueError):
        check(info)


def test_rejects_lost_future_causality_in_null():
    info = receipt()
    info["reports"]["scrambled"]["raw"]["future"][-1] = 1e-11
    with pytest.raises(ValueError):
        check(info)


def test_same_prior_thresholds():
    assert gate.protocol()["directions"] == gate.numeric.RULES
