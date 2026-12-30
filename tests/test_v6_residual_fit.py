import numpy as np
import pytest
import torch

from scripts import v6_residual_fit as fit


def problem():
    codes = np.repeat([6, 7, 8], 20)
    actors = np.repeat(np.arange(12).astype(str), 5)
    mask = np.arange(len(codes)) % 20 < 15
    votes = np.eye(8)[np.arange(len(codes)) % 4].astype(np.float32)
    rng = np.random.default_rng(781)
    cfg = fit.base.CFG | {
        "rank": 6,
        "epochs": 3,
        "batch": 16,
        "hidden": 12,
        "fusion": 16,
    }
    raw = {
        "classes": codes,
        "train": mask,
        "actor": actors,
        "votes": votes,
        "history": fit.ref.schedules(codes[~mask], actors[~mask], [10, 1001]),
    }
    data = rng.normal(size=(len(codes), 30)).astype(np.float32)
    samples = fit.prior.prepare(data, raw)
    z = torch.from_numpy(rng.normal(size=(len(codes), 3, 18)).astype(np.float32))
    return cfg, samples, z[mask], z[~mask]


def test_zero_information_is_the_published_training_path(tmp_path):
    cfg, samples, train, dev = problem()
    seed = 927
    path = tmp_path / "head.npz"
    fit.prior.learn(samples, seed, path, {}, cfg)
    net, stats = fit.prior.restore(path, {}, cfg)
    path = tmp_path / "ablate.npz"
    fit.learn(samples, train * 0, dev * 0, seed, path, {}, cfg, 3, 2.0)
    model, audit = fit.restore(path, {}, cfg, 18, 3, 2.0)
    assert stats == audit
    assert all(
        torch.equal(t, model.head.state_dict()[k]) for k, t in net.state_dict().items()
    )
    assert not model.update.right.any()


def test_fit_selects_first_best_replays_and_detects_tamper(tmp_path):
    cfg, samples, train, dev = problem()
    path = tmp_path / "update.npz"
    stamp = {"kind": "full"}
    fit.learn(samples, train, dev, 392, path, stamp, cfg, 3, 2.0)
    model, audit = fit.restore(path, stamp, cfg, 18, 3, 2.0)
    assert torch.count_nonzero(model.update.right) == 54
    assert not model.training and all(not p.requires_grad for p in model.parameters())
    data = fit.corrected(samples, model.update(samples.dev.x, dev))
    fit.prior.audit(model.head, data, audit)
    assert audit["epoch"] == np.argmin(audit["trace"]) + 1
    assert audit["score"] <= min(audit["trace"])
    with pytest.raises(ValueError):
        fit.restore(path, {"kind": "other"}, cfg, 18, 3, 2.0)
    with pytest.raises(ValueError):
        fit.learn(samples, train, dev, 392, path, stamp, cfg, 3, 2.0)
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(ValueError):
        fit.restore(path, stamp, cfg, 18, 3, 2.0)


def test_same_draws_reach_projected_and_uncompressed_prior():
    _, samples, train, _ = problem()
    tr = samples.train
    schedule = fit.ref.schedules(tr.codes.numpy(), tr.actor, [2])[0]
    draw = np.linspace(0, 1, len(train))
    expected = fit.ref.augment(train.flatten(1), schedule, draw).reshape_as(train)
    actual = fit.augment(train, schedule, draw)
    assert torch.equal(expected, actual)


def test_merge_bound_counts_only_numerical_ties():
    a = np.zeros((3, 8), np.float32)
    a[:, 0] = [2e-7, 0.2, 0.5]
    b = a.copy()
    b[0, 1] = 5e-7
    x = np.ones((3, 2), np.float32)
    result = fit.parity(x, x.copy(), a, b, "held")
    assert result["flips"] == 1 and result["decisions"] == 3
    with pytest.raises(ValueError):
        fit.parity(x, x + 0.001, a, b, "development")
    with pytest.raises(ValueError):
        fit.parity(x, x, a, b + 0.001, "held")
    b[0, 1] = np.nan
    with pytest.raises(ValueError):
        fit.parity(x, x, a, b, "held")
