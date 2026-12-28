import copy
import json

import numpy as np
import pytest
import torch
from test_v6_action import tiny

from scripts import run_v6_action_continue as run
from scripts import v6_action_continuation as report
from scripts import v6_action_continue_gpu as worker
from scripts import v6_action_gpu as base


@pytest.fixture()
def replay_plan():
    return copy.deepcopy(run.SPEC)


def test_compare_requires_sequence_bounds_token_equality_and_order(replay_plan):
    expected = torch.tensor([[-1.0, -2.0, 0.6], [-3.0, -3.0, 2.0]])
    changed = expected.clone()
    changed[0, 0] += 1e-6
    result = worker.comparison(expected, changed, replay_plan)
    assert 0 < result["max_diff"] < 1e-5 and not result["bitwise"]
    assert worker.comparison(expected, expected, replay_plan)["bitwise"]
    for row, col, value in [
        (0, 1, -2.001),
        (1, 1, -3.000001),
        (0, 2, 0.6000001),
        (0, 2, float("nan")),
    ]:
        changed = expected.clone()
        changed[row, col] = value
        with pytest.raises(ValueError):
            worker.comparison(expected, changed, replay_plan)
    for wrong in [expected.double(), expected[1:], expected.flatten(), expected[:, :2]]:
        with pytest.raises(ValueError):
            worker.comparison(expected, wrong, replay_plan)


def test_ce_replay_all_metrics_required(replay_plan):
    x = torch.tensor([[-1.0, -2.0, 0.6], [-3.0, -3.0, 2.0]])
    reference = base.metrics(x, 4.0)
    assert worker.ce_check(x, reference, 4.0, replay_plan) == reference
    for key in [*reference, "added"]:
        changed = reference.copy()
        changed[key] = changed.get(key, 0.0) + (
            0.00003 if key in {"positive_ce", "softplus"} else 1e-12
        )
        with pytest.raises(ValueError):
            worker.ce_check(x, changed, 4.0, replay_plan)


def test_preserved_failure_is_a_precondition(replay_plan):
    evidence = run.failure()
    assert evidence["job"] == replay_plan["failed_job"]
    assert run.validate_source(evidence, evidence["setup"], replay_plan) == evidence["assets"]
    for k, v in [
        ("stress_references_read", True),
        ("generations", 1),
        ("job", "0" * 32),
        ("ce_history", []),
        ("promotion", True),
    ]:
        with pytest.raises(ValueError):
            run.validate_source(evidence | {k: v}, evidence["setup"], replay_plan)
    with pytest.raises(ValueError):
        run.validate_source(evidence, evidence["setup"] | {"trainer": "changed"}, replay_plan)


def prepare_completed(directory, replay_plan):
    model, plan, manifest = tiny(directory)
    cfg = worker.settings(plan, manifest)
    cf = directory / "recovered"
    cf.mkdir()
    train = base.read(directory, "train", manifest, plan)
    dev = base.read(directory, "dev", manifest, plan)
    scores = base.evaluate(model, dev, cfg)
    np.save(cf / "base_dev.npy", scores.numpy(), allow_pickle=False)
    fit = base.fit(model, train, dev, "ce", cfg, plan, cf, scores)
    records = [
        {"epoch": i + 1, "dev": metrics, "train_rounded": round(fit["train"][i], 5)}
        for i, metrics in enumerate(fit["validation"])
    ]
    evidence = {
        "ce_history": records,
        "assets": {p.name: base.qa.digest(p) for p in cf.iterdir() if p.name != "ce_dev.npy"},
    }
    (cf / "ce_dev.npy").unlink()
    replay_plan["guards"]["cross_process_base"]["shape"] = [len(scores), 3]
    out = directory / "results"
    out.mkdir()
    return model, plan, manifest, evidence, out


def test_recovery_only_fits_missing_arms_and_holds_parameters_fixed(
    tmp_path, monkeypatch, replay_plan
):
    model, plan, manifest, prior, out = prepare_completed(tmp_path, replay_plan)
    calls = []
    fit = base.fit

    def train(*args):
        calls.append(args[3])
        return fit(*args)

    monkeypatch.setattr(base, "fit", train)
    before = worker.model_hash(model)
    mode = torch.are_deterministic_algorithms_enabled()
    result = worker.experiment(model, plan, manifest, tmp_path, out, replay_plan, prior)
    assert mode == torch.are_deterministic_algorithms_enabled()
    assert calls == ["whole", "token", "shuffled"]
    assert result["generated"] == {a: 7 for a in plan["generation"]}
    assert result["arms"]["ce"]["from_history"] == prior["ce_history"]
    assert np.load(out / "ce_dev.npy", allow_pickle=False).shape == (4, 3)
    assert base.qa.digest(out / "ce.pt") == prior["assets"]["ce.pt"]
    assert not getattr(model, "_reply_adapters_connected", False)
    assert set(result["integrity"]["weights"].values()) == {before}
    assert worker.model_hash(model) == before
    assert len(result["integrity"]["legacy"]) == 2
    assert len(result["integrity"]["weights"]) >= 11
    report.verify_dev(out, result, plan, prior, replay_plan, 8, require_cuda=False)
    wrong = copy.deepcopy(result)
    wrong["integrity"]["weights"]["after_ce"] = "b" * 64
    with pytest.raises(ValueError):
        report.verify_dev(out, wrong, plan, prior, replay_plan, 8, require_cuda=False)
    wrong = copy.deepcopy(result)
    wrong["arms"]["shuffled"]["validation"][0]["margin"] += 0.01
    with pytest.raises(ValueError):
        report.verify_dev(out, wrong, plan, prior, replay_plan, 8, require_cuda=False)


def test_corrupt_recovery_exits_before_stress(tmp_path, monkeypatch, replay_plan):
    model, plan, manifest, prior, out = prepare_completed(tmp_path, replay_plan)
    (tmp_path / "recovered" / "ce.pt").write_bytes(b"altered")
    read = base.read

    def monitored(*args):
        assert args[1] != "stress"
        return read(*args)

    monkeypatch.setattr(base, "read", monitored)
    mode = torch.are_deterministic_algorithms_enabled()
    with pytest.raises(ValueError, match="checkpoint"):
        worker.experiment(model, plan, manifest, tmp_path, out, replay_plan, prior)
    assert mode == torch.are_deterministic_algorithms_enabled()
    assert not list(out.glob("*.npz"))


def test_staged_input_names_and_order(replay_plan):
    assert replay_plan["fits"] == list(run.PLAN["generation"])[2:]
    assert not replay_plan["promotion"]
    assert replay_plan["attempts"] == 1
    assert replay_plan["frozen_plan"] == run.ps.committed(run.prior.data.PLAN)
    assert json.loads(run.PROTOCOL.read_bytes()) == replay_plan
