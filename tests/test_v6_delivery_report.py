import copy

import numpy as np
import pytest
import torch

from scripts import v6_delivery_fit as gpu
from scripts import v6_delivery_report as report


def fixture():
    cfg = report.data.TRAINING | {"embedding_dimension": 8}
    vals = np.array(
        [
            [-0.6, -1.6, -1.1, -1.4, -1.2, -1.2, -1.5, -1.5],
            [-0.5, -1.6, -1.1, -1.4, -1.2, -1.2, -1.5, -1.5],
            [-0.5, -1.6, -1.1, -1.4, -1.2, -1.2, -1.5, -1.5],
        ],
        np.float32,
    )
    costs = [float(gpu.reply.objective(torch.from_numpy(v).double(), cfg).mean()) for v in vals]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(cfg["seed"])
        table = gpu.DeliveryTokens(8, 0.04)
        initial = gpu.fingerprint(table.codes)
        with torch.no_grad():
            table.codes[0, 1] += 1
    orders = []
    for step in range(1, 4):
        idx = torch.randperm(12, generator=torch.Generator().manual_seed(cfg["seed"] + step))
        orders.append(gpu.fingerprint(idx))
    info = {
        "epoch": 2,
        "validation": costs,
        "training": [1.0, 0.5, 0.3],
        "replay_error": 0.0003,
        "parameters": table.trainable,
        "orders": orders,
        "initial": initial,
        "swaps": [0] * 3,
        "rms": 0.04,
    }
    return table, info, vals, cfg


def test_reproduce_cost_order_and_first_winning_epoch():
    table, info, vals, cfg = fixture()
    record = report.audit(table, info, vals, cfg, "requested", 12, 2)
    assert record["selected"] == 2
    assert record["both"] == 1 and record["tied"] == 2
    assert record["preferred"] == 2
    info["swaps"] = [int(gpu.reply.exchange(12, i, cfg["seed"]).sum()) for i in range(1, 4)]
    assert report.audit(table, info, vals, cfg, "randomized", 12, 2) == record
    with pytest.raises(ValueError):
        report.audit(table, info, vals, cfg, "requested", 12, 2)


@pytest.mark.parametrize(
    "field,value",
    [
        ("epoch", 3),
        ("orders", ["x"] * 3),
        ("swaps", [0, 1, 0]),
        ("validation", [1.0, 0.8, 0.9]),
        ("initial", "invalid"),
        ("rms", 0.03),
        ("training", [np.nan, 1.0, 1.0]),
        ("parameters", 100),
        ("replay_error", 0.006),
    ],
)
def test_tampered_fit_fails_before_release(field, value):
    table, info, vals, cfg = fixture()
    with pytest.raises(ValueError):
        report.audit(table, info | {field: value}, vals, cfg, "requested", 12, 2)


def test_reject_nonfinite_positive_partial_and_out_of_order_score_traces():
    table, info, vals, cfg = fixture()
    for invalid in (vals[:2], vals[::-1], vals.T, vals + 2, vals * np.nan, vals[:, 1:]):
        with pytest.raises(ValueError):
            report.audit(table, info, invalid, cfg, "requested", 12, 2)


def test_compare_runs_requires_distinct_outputs_and_same_initialization():
    _, info, _, _ = fixture()
    left = {"job": "a", "fit": info, "inputs": "same", "outputs": {"table.pt": "one"}}
    right = copy.deepcopy(left)
    right.update(job="b", outputs={"table.pt": "two"})
    report.paired(left, right)
    for field in ("initial", "orders", "rms", "parameters"):
        with pytest.raises(ValueError):
            report.paired(left, right | {"fit": info | {field: None}})
    for field in ("job", "outputs"):
        with pytest.raises(ValueError):
            report.paired(left, right | {field: left[field]})
