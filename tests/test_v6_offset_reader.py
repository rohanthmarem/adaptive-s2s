from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from scripts import v6_consensus_reader as baseline
from scripts import v6_offset_reader as reader
from scripts import v6_offset_score as score


@pytest.fixture
def case():
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(981)
    codes = 6 + torch.arange(36) % 3
    actor = np.array([str(i // 6) for i in range(36)])
    target = torch.eye(8)[(torch.arange(36) // 5) % 4]
    tr = reader.ref.Block(
        torch.randn(36, 14, generator=gen),
        target,
        codes,
        actor,
        reader.ref.masses(codes),
    )
    dev = replace(
        tr, x=torch.randn(36, 14, generator=gen), actor=np.char.add("dev", actor)
    )
    history = np.full((2, 36, reader.ref.HISTORY), -1, np.int32)
    panel = reader.ref.Data(tr, dev, history, np.zeros(14), np.ones(14))
    return panel, reader.CFG | {
        "rank": 2,
        "hidden": 9,
        "fusion": 8,
        "batch": 12,
        "epochs": 3,
    }


def fit(algorithm, arm, case, path):
    data, cfg = case
    meta = {"arm": arm}
    if algorithm is baseline:
        cfg = baseline.CFG | cfg
    algorithm.learn(data, 522, arm, path, meta, cfg)
    net, info = baseline.reload(path, meta, cfg)
    baseline.prior.audit(net, data, info)
    assert not net.training and not any(p.requires_grad for p in net.parameters())
    return info, torch.cat([p.flatten() for p in net.parameters()])


def test_unshifted_fit_reproduces_original_including_parameters(case, tmp_path):
    original = fit(baseline, "plain", case, tmp_path / "original.npz")
    direct = fit(reader, "plain", case, tmp_path / "plain.npz")
    assert original[0] == direct[0]
    assert torch.equal(original[1], direct[1])
    with pytest.raises(ValueError):
        fit(reader, "plain", case, tmp_path / "plain.npz")


def test_offsets_apply_to_earlier_turns_and_training_only(case, tmp_path):
    panel, cfg = case
    tr, dev = panel.train.x.clone(), panel.dev.x.clone()
    history_inputs = []
    augment = reader.ref.augment

    def capture(x, *args):
        history_inputs.append(x.clone())
        return augment(x, *args)

    with patch.object(reader.ref, "augment", side_effect=capture):
        fitted = fit(reader, "shift", case, tmp_path / "shift.npz")
    assert torch.equal(tr, panel.train.x) and torch.equal(dev, panel.dev.x)
    assert len(history_inputs) == cfg["epochs"]
    assert all(not torch.equal(row, tr) for row in history_inputs)
    assert not torch.equal(history_inputs[0], history_inputs[-1])
    repeated = fit(reader, "shift", case, tmp_path / "again.npz")
    assert torch.equal(fitted[1], repeated[1])
    assert fitted[0] == repeated[0]
    for name in ("rotated", "raw", "plain"):
        control = fit(reader, name, case, tmp_path / f"{name}.npz")
        assert not torch.equal(fitted[1], control[1])


def test_check_validation_selection_and_temperature():
    trial = {
        "score": 1.1,
        "epoch": 1,
        "trace": [1.2],
        "inverse_temperature": 2.0,
        "seed": 22,
        "file": "A",
    }
    old = {"selected": 1, "cases": [[trial]]}
    new = {"selected": 1, "cases": [[trial | {"file": "B"}]]}
    reader.check_plain(new, old)
    for field in ("score", "epoch", "trace", "seed", "inverse_temperature"):
        with pytest.raises(ValueError):
            reader.check_plain({"selected": 1, "cases": [[trial | {field: None}]]}, old)
    with pytest.raises(ValueError):
        reader.check_plain(new | {"selected": 0}, old)


def test_matched_capacity_and_view_order():
    projected = {k: np.full((3, 2), n, np.float32) for n, k in enumerate(baseline.KEYS)}
    for arm, views in reader.ARMS.items():
        joined = reader.join(projected, arm, 2)
        assert joined.shape == (3, 14)
        for i, key in enumerate(views):
            np.testing.assert_array_equal(joined[:, 2 * i : 2 * i + 2], projected[key])
    with pytest.raises(ValueError):
        reader.join(projected, "consensus", 2)


def records():
    return {
        method: {
            d: {
                "listener_ce": {"delta": -0.01, "ci": [-0.03, -0.002], "valid": 10000},
                "majority_accuracy": {"delta": 0.001},
            }
            for d in [*reader.DOMAINS, "equal_domain"]
        }
        for method in score.comparators()
    }


@pytest.mark.parametrize(
    "claim,arm",
    [("vote_correction", "raw"), ("last_four", "twenty"), ("adaptation", "aligned")],
)
def test_component_claim_needs_own_control_and_primary(claim, arm):
    source = records()
    assert score.gates(source)[claim]
    source[arm + ".self"]["equal_domain"]["listener_ce"]["ci"][1] = 0
    outcome = score.gates(source)
    assert outcome["passed"] and not outcome[claim] and not outcome["causal_size"]
    for key in score.RULE["gates"]["upper_ci_below_zero_against"]:
        source = records()
        source[key]["equal_domain"]["listener_ce"]["ci"][1] = 0
        assert not score.gates(source)[claim] and not score.gates(source)["passed"]


def test_gate_cannot_substitute_lower_accuracy_or_one_improved_domain():
    for metric, value in (("listener_ce", -0.004999), ("majority_accuracy", -0.0001)):
        source = records()
        source["late.self"]["equal_domain"][metric]["delta"] = value
        assert not score.gates(source)["passed"]
    source = records()
    for d in reader.DOMAINS[:2]:
        source["late.self"][d]["listener_ce"]["delta"] = 0
        source["late.self"][d]["listener_ce"]["ci"][1] = 0.002
    assert not score.gates(source)["passed"]
    source.pop("shift.repeated_current")
    with pytest.raises(ValueError):
        score.gates(source)
