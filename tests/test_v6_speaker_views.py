import numpy as np
import pytest
import torch

from scripts import v6_speaker_views as fit


def config():
    return dict(fit.CFG, rank=4, hidden=6, fusion=8, epochs=3, batch=7)


def panel():
    rng = np.random.default_rng(31)
    classes = np.repeat([6, 7, 8], 16).astype(np.int32)
    train = np.tile(np.arange(16) < 12, 3)
    actor = np.arange(48) // 4
    votes = np.eye(8, dtype=np.float32)[np.arange(48) % 5] * 0.8
    votes[:, 1] += 0.2
    history = fit.ref.schedules(classes[~train], actor[~train], [4, 8])
    raw = {"classes": classes, "votes": votes, "actor": actor, "history": history, "train": train}
    views = {k: rng.normal(size=(48, 4)).astype(np.float32) for k in fit.PLAN["widths"]}
    return views, raw


def test_control_width_and_unlabeled_inputs_do_not_depend_on_selection():
    views, raw = panel()
    for arm, keys in fit.PLAN["views"].items():
        joined = fit.concatenate(views, arm, 4)
        assert joined.shape == (48, 20)
        for j, key in enumerate(keys):
            np.testing.assert_array_equal(joined[:, j * 4 : (j + 1) * 4], views[key])
        blocks = fit.prepare(joined, raw)
        np.testing.assert_array_equal(blocks.train.x.numpy(), joined[raw["train"]])
        np.testing.assert_array_equal(blocks.dev.x.numpy(), joined[~raw["train"]])
        assert torch.isclose(blocks.train.weights.sum(), torch.tensor(1.0))
    for rows in (views["small"][:-1], views["small"].astype(np.float64), views["small"] * np.nan):
        with pytest.raises(ValueError):
            fit.concatenate(views | {"middle": rows}, "wide", 4)
    with pytest.raises(ValueError):
        fit.concatenate(views, "teacher", 4)
    with pytest.raises(ValueError):
        fit.prepare(joined, raw | {"actor": np.zeros_like(raw["actor"])})


def test_row_and_branch_losses_respect_visible_labels_and_domain_mass():
    joint = torch.zeros(3, 8, requires_grad=True)
    individual = torch.zeros(3, 5, 8, requires_grad=True)
    codes = torch.tensor([6, 7, 8])
    target = torch.eye(8)[[0, 1, 2]]
    loss = fit.risk(joint, individual, target, codes, 0.2)
    np.testing.assert_allclose(loss.detach().numpy(), np.log([6, 8, 8]) * 1.2, rtol=1e-6)
    loss.mean().backward()
    assert torch.count_nonzero(individual.grad[0, :, 6:]) == 0
    assert torch.all(individual.grad[:, :, :6] != 0)
    assert joint.grad[1, 4] == joint.grad[1, 6]
    with pytest.raises(ValueError):
        fit.risk(joint, individual, torch.eye(8)[[7, 1, 2]], codes, 0.2)


def test_exact_checkpoint_replay_same_seed_and_frozen_temperature(tmp_path):
    views, raw = panel()
    cfg = config()
    data = fit.prepare(fit.concatenate(views, "wide", 4), raw)
    meta = {"trial": "fixture"}
    path = tmp_path / "trial.npz"
    fit.learn(data, 441, path, meta, cfg)
    model, stats = fit.restore(path, meta, cfg)
    fit.audit(model, data, stats)
    assert 0.25 <= stats["inverse_temperature"] <= 3
    assert stats["epoch"] == int(np.argmin(stats["trace"])) + 1
    assert 0 < stats["score"] <= min(stats["trace"]) + 1e-6
    other = tmp_path / "other.npz"
    fit.learn(data, 441, other, meta, cfg)
    duplicate, replay = fit.restore(other, meta, cfg)
    assert replay == stats
    assert all(
        torch.equal(a, b) for a, b in zip(model.parameters(), duplicate.parameters(), strict=True)
    )
    with pytest.raises(ValueError):
        fit.audit(model, data, stats | {"score": stats["score"] + 0.1})
    with pytest.raises(ValueError):
        fit.restore(path, {"trial": "changed"}, cfg)
    with pytest.raises(ValueError):
        fit.restore(path, meta, cfg | {"epochs": 27})
    with pytest.raises(ValueError):
        fit.learn(data, 880, path, meta, cfg)


def test_history_arms_start_equal_and_do_not_use_later_clips():
    torch.manual_seed(519)
    cfg = config()
    model = fit.network(cfg).eval()
    x = torch.randn(4, 20)
    earlier = np.full((1, 4, fit.ref.HISTORY), -1, np.int32)
    earlier[0, 1, 0] = 0
    other = earlier.copy()
    other[0, 1, 0] = 2
    part = {"self": earlier, "foreign": other}
    y = fit.estimate(model, x, part, 0.72)
    assert set(y) == set(fit.CFG["names"])
    assert y["self"].shape == (1, 4, 8)
    np.testing.assert_array_equal(y["empty"][0, 0], y["self"][0, 0])
    assert not np.array_equal(y["self"][0, 1], y["foreign"][0, 1])
    x[2:] += 1.25
    late = fit.estimate(model, x, part, 0.72)
    np.testing.assert_array_equal(y["self"][0, :2], late["self"][0, :2])
    with pytest.raises(ValueError):
        fit.estimate(model, x, part | {"foreign": np.zeros_like(other)}, 0.72)


def test_power_selected_across_all_seeds_instead_of_best_trial():
    def rows(*scores):
        return [{"score": v, "seed": seed} for seed, v in zip(fit.SEEDS, scores, strict=True)]

    results = [rows(0.05, 3.0, 1.9), rows(1.28, 1.28, 1.28)]
    assert fit.select(results) == 1
    assert fit.select([results[1], results[1]]) == 0
    for failed in (
        [results[0]],
        [results[0][:-1], results[1]],
        [rows(0.3, np.nan, 0.2), results[1]],
        [results[0][::-1], results[1]],
    ):
        with pytest.raises(ValueError):
            fit.select(failed)


def test_calibration_predicts_only_from_complete_frozen_cases(tmp_path, monkeypatch):
    cfg = config() | {"epochs": 1}
    rng = np.random.default_rng(195)
    _, raw = panel()
    source = {k: rng.normal(size=(48, 6)).astype(np.float32) for k in fit.PLAN["widths"]}
    monkeypatch.setattr(fit.pool, "ROOT", tmp_path)
    stamp = {"experiment": "fixture"}
    bases, proof = fit.projections(source, raw["train"], stamp, True, cfg)
    assert set(proof) == set(source)
    for name in source:
        np.testing.assert_allclose(
            bases[name].mean, source[name][raw["train"]].astype(np.float64).mean(0)
        )
    projected = [fit.transform(source, bases, power) for power in cfg["exponents"]]
    meta = stamp | {"projection": proof}
    with pytest.raises(ValueError):
        fit.calibrate("wide", projected, raw, meta, False, cfg)
    trained = fit.calibrate("wide", projected, raw, meta, True, cfg)
    record = fit.calibrate("wide", projected, raw, meta, False, cfg)
    assert record == trained
    assert len(record["cases"]) == 2
    assert all([trial["seed"] for trial in group] == list(fit.SEEDS) for group in record["cases"])
    x = projected[record["selected"]]
    schedule = np.full((2, 48, fit.ref.HISTORY), -1, np.int32)
    source_order = {"self": schedule, "foreign": schedule.copy()}
    z = fit.predict("wide", x, source_order, record, meta, cfg)
    assert z.shape == (len(fit.SEEDS), 4, 2, 48, 8)
    first = np.broadcast_to(z[:, :1, :1], z[:, :3].shape)
    np.testing.assert_array_equal(first, z[:, :3])
    with pytest.raises(ValueError):
        fit.predict(
            "wide", x, source_order, record | {"selected": 1 - record["selected"]}, meta, cfg
        )
    with pytest.raises(ValueError):
        fit.calibrate("wide", projected, raw, {"experiment": "modified"}, True, cfg)
    held = {k: a.copy() for k, a in source.items()}
    held["small"][~raw["train"]] += 100
    frozen, same = fit.projections(held, raw["train"], stamp, False, cfg)
    assert proof == same
    np.testing.assert_array_equal(bases["small"].axes, frozen["small"].axes)
    with pytest.raises(ValueError):
        fit.projections(source, ~raw["train"], stamp, False, cfg)
