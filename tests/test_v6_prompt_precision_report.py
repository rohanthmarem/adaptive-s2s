import copy

import numpy as np
import pytest

from scripts import v6_prompt_precision_report as report


def candidate():
    return {
        "generated": np.ones((15, 23), dtype=np.int64),
        "lengths": np.ones(15, dtype=np.int64) * 23,
        "logp": np.tile(-np.arange(5, dtype=np.float32), (15, 1)),
    }


@pytest.mark.parametrize(
    "failure", ["greedy", "shape", "length", "margin", "absolute", "keys", "inf", "nan", "empty"]
)
def test_invalid_reproduction(failure):
    a, b = candidate(), candidate()
    if failure == "greedy":
        b["generated"][0, 0] = 3
    if failure == "shape":
        b["logp"] = b["logp"][:5]
    if failure == "length":
        b["lengths"][2] = 22
    if failure == "margin":
        a["logp"][2, 0] = a["logp"][2, 1]
        b["logp"][2, 0] = a["logp"][2, 1] + 2e-6
    if failure == "absolute":
        b["logp"] += 2e-5
    if failure == "keys":
        b["extra"] = b["lengths"]
    if failure == "inf":
        b["logp"][0, 0] = float("inf")
    if failure == "nan":
        b["logp"][0, 0] = float("nan")
    if failure == "empty":
        b["generated"] = b["generated"][:, :0]
    with pytest.raises(ValueError):
        report.compare(a, b, required=True)


def test_absolute_threshold_with_ordering():
    a, b = candidate(), candidate()
    b["logp"][3, 2] += 0.000004
    result = report.compare(a, b, required=True)
    assert 0 < result["max_abs"] < 1e-5
    assert result["over"] == 0 and result["flips"] == 0
    assert result["identical"] == 15 and result["pass"]


def test_between_path_differences_retained_including_directional_tie():
    a, b = candidate(), candidate()
    b["logp"][2, 0] = -1.0
    b["generated"][0, 0] = 3
    b["lengths"][0] = 1
    result = report.compare(a, b, required=False)
    assert result["max_abs"] == 1 and result["over"] == 1 and result["flips"] == 1
    assert result["identical"] == 14 and result["pass"] is False


def sample(n):
    return {
        "size": n,
        "values": n * 8 * 1024,
        "float_changed": n * 4 if n != 5 else 0,
        "half_changed": 2 if n != 5 else 0,
        "max_abs": 0.0001 if n != 5 else 0.0,
    }


def traces():
    return {
        "greedy": [sample(5) for _ in range(3)],
        "scores": [sample(8) for _ in range(9)] + [sample(3)],
        "probes": [sample(n) for n in (1, 3, 5, 8)],
    }


@pytest.mark.parametrize(
    "alter",
    [
        "sizes",
        "fields",
        "negative",
        "not_integer",
        "float",
        "half",
        "impossible",
        "nan",
        "extra",
        "zero",
        "greedy",
        "scores",
        "probes",
    ],
)
def test_diagnostics_require_all_observations(alter):
    data = traces()
    samples = {"greedy": [5] * 3, "scores": [8] * 9 + [3], "probes": [1, 3, 5, 8]}
    report.audit_trace(data, samples)
    entry = data["scores"][0]
    if alter == "sizes":
        entry["size"] = 7
    if alter == "fields":
        entry.pop("size")
    if alter == "negative":
        entry["half_changed"] = -1
    if alter == "not_integer":
        entry["half_changed"] = 1.0
    if alter == "float":
        entry["float_changed"] = 90000
    if alter == "half":
        entry["half_changed"] = 90000
    if alter == "impossible":
        entry["half_changed"] = 55
    if alter == "nan":
        entry["max_abs"] = float("nan")
    if alter == "extra":
        data["X"] = []
    if alter == "zero":
        entry["max_abs"] = 0.0
    if alter in samples:
        data[alter].pop()
    with pytest.raises(ValueError):
        report.audit_trace(data, samples)


@pytest.mark.parametrize(
    "key", ["transfer", "initial", "pooled", "reverse", "shared", "uniform", "text", "zero"]
)
def test_required_comparisons_cannot_be_skipped(key):
    groups = {k: candidate() for k in report.gpu.CONDITIONS}
    banks = {k + ".npz": arr for k, arr in groups.items()}
    banks |= {"cached_" + k + ".npz": copy.deepcopy(v) for k, v in groups.items()}
    banks |= {"repeat_" + k + ".npz": copy.deepcopy(v) for k, v in groups.items()}
    banks["old_bridge.npz"] = candidate()
    assert len(report.matches(banks, groups)["cached"]) == 8
    for prefix in ("cached_", "repeat_"):
        current = copy.deepcopy(banks)
        current[prefix + key + ".npz"]["logp"][0, 0] += 0.01
        with pytest.raises(ValueError):
            report.matches(current, groups)


@pytest.mark.parametrize(
    "first,other", [(True, True), (True, False), (False, True), (False, False)]
)
def test_joint_gate_never_selects_the_better_precision(first, other):
    a = {"gate": {"passed": first, "initialization": True, "specificity": True, "larger": True}}
    b = {"gate": {"passed": other, "initialization": True, "specificity": True, "larger": True}}
    result = report.gate(a, b)
    assert result["passed"] is (first and other)
    assert result["larger"] is (first and other)
    assert result["promote"] is False
    assert result["confirmatory"] is False
