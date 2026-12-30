from dataclasses import replace

import numpy as np
import pytest
import torch

from scripts import v6_consensus_reader as baseline
from scripts import v6_mixture_reader as reader
from scripts import v6_mixture_score as score


@pytest.fixture
def case():
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(981)
    codes = 6 + torch.arange(36) % 3
    actor = np.array([str(i // 6) for i in range(36)])
    target = torch.eye(8)[(torch.arange(36) // 5) % 4]
    target = target * 0.65 + target.roll(1, 0) * 0.35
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
    net, info = algorithm.reload(path, meta, cfg)
    baseline.prior.audit(net, data, info)
    assert not net.training and not any(p.requires_grad for p in net.parameters())
    return info, torch.cat([p.flatten() for p in net.parameters()])


def test_single_branch_fit_reproduces_original_including_parameters(case, tmp_path):
    original = fit(baseline, "plain", case, tmp_path / "original.npz")
    direct = fit(reader, "plain", case, tmp_path / "plain.npz")
    assert original[0] == direct[0]
    assert torch.equal(original[1], direct[1])
    with pytest.raises(ValueError):
        fit(reader, "plain", case, tmp_path / "plain.npz")


def test_listener_objective_changes_decisions_at_fixed_capacity(case, tmp_path):
    data, cfg = case
    before = data.train.x.clone(), data.dev.x.clone(), data.train.target.clone()
    primary = fit(reader, "split", case, tmp_path / "split.npz")
    repeat = fit(reader, "split", case, tmp_path / "repeat.npz")
    assert primary[0] == repeat[0]
    assert torch.equal(primary[1], repeat[1])
    for name in ("capacity", "same"):
        control = fit(reader, name, case, tmp_path / f"{name}.npz")
        assert control[1].shape == primary[1].shape
        assert not torch.equal(primary[1], control[1])
        assert primary[0]["trace"] != control[0]["trace"]
    for name in ("aligned", "sixteen", "twenty"):
        identical = fit(reader, name, case, tmp_path / f"{name}.npz")
        assert torch.equal(primary[1], identical[1])
        assert primary[0] == identical[0]
    for expected, actual in zip(
        before, (data.train.x, data.dev.x, data.train.target), strict=True
    ):
        assert torch.equal(expected, actual)
    with pytest.raises(ValueError):
        reader.reload(tmp_path / "split.npz", {"arm": "same"}, cfg)


def test_same_vote_control_equals_split_for_unanimous_rows(case, tmp_path):
    panel, cfg = case
    target = torch.eye(8)[panel.train.target.argmax(dim=1)]
    fixed = replace(panel, train=replace(panel.train, target=target)), cfg
    split = fit(reader, "split", fixed, tmp_path / "split.npz")
    same = fit(reader, "same", fixed, tmp_path / "same.npz")
    capacity = fit(reader, "capacity", fixed, tmp_path / "capacity.npz")
    assert torch.equal(split[1], same[1])
    assert not torch.equal(capacity[1], same[1])


def test_no_extra_mix_or_training_on_the_plain_arm(case, tmp_path):
    baseline_fit = fit(reader, "plain", case, tmp_path / "plain.npz")
    mixed = fit(reader, "split", case, tmp_path / "mix.npz")
    assert mixed[1].numel() - baseline_fit[1].numel() == 9 * (case[1]["fusion"] + 1)
    with pytest.raises(ValueError):
        reader.learn(case[0], 15, "unknown", tmp_path / "junk.npz", {}, case[1])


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
    [("last_four", "twenty"), ("adaptation", "aligned")],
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
    source.pop("split.repeated_current")
    with pytest.raises(ValueError):
        score.gates(source)
