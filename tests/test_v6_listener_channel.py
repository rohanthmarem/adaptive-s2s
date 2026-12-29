import copy

import numpy as np
import pytest
import torch

from scripts import v6_listener_channel as fit

MINI = fit.CFG | {"rank": 3, "hidden": 8, "fusion": 12, "batch": 12, "epochs": 2}


def data():
    rng = np.random.default_rng(464)
    train = np.repeat([True, False], [54, 18])
    actors = np.repeat(np.arange(12), 6)
    codes = np.tile(np.repeat([6, 7, 8], 6), 4)
    y = np.tile(np.arange(6, dtype=np.int64), 12)
    votes = np.eye(8, dtype=np.float32)[y]
    history = fit.ref.schedules(codes[~train], actors[~train], [915, 916])
    return {
        "train": train,
        "actor": actors,
        "classes": codes,
        "y": y,
        "votes": votes,
        "history": history,
    }, {k: rng.normal(size=(len(y), 3)).astype("f") for k in fit.NAMES}


def test_protocol():
    assert fit.design() == fit.CFG
    assert fit.ARMS["marginal"] == ["late", "channel", "intended"]
    assert fit.ARMS["parallel"] == ["late", "direct", "intended"]
    assert len(fit.NAMES) == 9


@pytest.mark.parametrize("arm", list(fit.ARMS))
def test_join_is_per_arm_ordered(arm):
    _, values = data()
    x = fit.join(values, arm, 3)
    assert x.shape == (72, 15)
    for i, name in enumerate(fit.PLAN["views"][fit.ARMS[arm][0]]):
        assert np.array_equal(x[:, 3 * i : 3 * (i + 1)], values[name])


@pytest.mark.parametrize("bad", ["empty", "rank", "nonfinite", "type", "extra", "short", "removed"])
def test_reject_changed_taps(bad):
    _, values = data()
    if bad == "empty":
        values = {k: v[:0] for k, v in values.items()}
    elif bad == "rank":
        values["wf16"] = values["wf16"][:, :2]
    elif bad == "nonfinite":
        values["wide_delta"][0, 0] = np.inf
    elif bad == "type":
        values["pair24"] = values["pair24"].astype("d")
    elif bad == "extra":
        values["raw"] = values["wf16"]
    elif bad == "short":
        values["final"] = values["final"][:-1]
    else:
        del values["wf12"]
    with pytest.raises(ValueError):
        fit.join(values, "marginal", 3)


@pytest.mark.parametrize("arm", list(fit.ARMS))
def test_supervision_respects_split(arm):
    raw, _ = data()
    labels = fit.targets(raw, arm, 13)
    if arm == "unsupervised":
        assert labels is None
        return
    train = raw["train"]
    assert labels.shape == (54,) and labels.dtype == torch.long
    assert torch.equal(labels, torch.from_numpy(raw["y"][train])) == (arm != "exchanged")
    raw["y"][~train] = 800
    assert torch.equal(fit.targets(raw, arm, 13), labels)
    if arm == "exchanged":
        assert not torch.equal(fit.targets(raw, arm, 14), labels)
        assert torch.equal(labels.reshape(-1, 6).sort(1).values, torch.arange(6).repeat(9, 1))


@pytest.mark.parametrize("arm", ["marginal", "parallel", "unsupervised"])
def test_registered_loss(arm):
    raw, views = data()
    labels = fit.targets(raw, arm, 11)
    tr = fit.prior.prepare(fit.join(views, arm, 3), raw).train
    net = fit.network(arm, MINI).eval()
    x = net.components(tr.x, tr.x)
    risk = fit.prior.risk(*x[:2], tr.target, tr.codes, MINI["auxiliary"])
    if labels is not None:
        risk = risk + 0.35 * torch.nn.functional.cross_entropy(x[2], labels, reduction="none")
    torch.testing.assert_close(risk, fit.objective(x, tr.target, tr.codes, labels, MINI))


@pytest.mark.parametrize("bad", ["arm", "index", "bool_index", "seed"])
def test_cases_are_restricted(bad):
    args = ["marginal", 0, fit.SEEDS[0], {}]
    if bad == "arm":
        args[0] = "oracle"
    if bad == "index":
        args[1] = 2
    if bad == "bool_index":
        args[1] = False
    if bad == "seed":
        args[2] = -37
    with pytest.raises(ValueError):
        fit.case(*args)


@pytest.mark.parametrize("arm", ["marginal", "parallel", "exchanged", "unsupervised"])
def test_train_select_replay(arm, tmp_path, monkeypatch):
    monkeypatch.setattr(fit, "ROOT", tmp_path)
    torch.set_num_threads(1)
    raw, values = data()
    stacked = [values, {k: v * 0.5 for k, v in values.items()}]
    record = fit.calibrate(arm, stacked, raw, {}, True, MINI)
    assert record == fit.calibrate(arm, stacked, raw, {}, False, MINI)
    assert len(record["cases"]) == 2
    raw["y"][~raw["train"]] = 100
    assert record == fit.calibrate(arm, stacked, raw, {}, False, MINI)
    part = {"self": raw["history"], "foreign": raw["history"].copy()}
    dev = [{k: v[~raw["train"]] for k, v in layer.items()} for layer in stacked]
    captured = fit.predict(arm, dev, part, record, {}, MINI)
    assert captured.shape == (3, 4, 2, 18, 8)
    assert np.array_equal(captured[:, 0], captured[:, 1])
    altered = copy.deepcopy(record)
    altered["cases"][altered["selected"]][0]["epoch"] += 1
    with pytest.raises(ValueError):
        fit.predict(arm, dev, part, altered, {}, MINI)
    with pytest.raises(ValueError):
        fit.predict(arm, dev, part, record, {"other": True}, MINI)


def test_missing_development_lock(monkeypatch, tmp_path):
    monkeypatch.setattr(fit, "FIT", tmp_path / "missing.json")
    with pytest.raises(ValueError):
        fit.predictions(dict.fromkeys(fit.DOMAINS), True)


def test_unregistered_inputs_rejected(monkeypatch):
    cfg = copy.deepcopy(fit.PLAN)
    cfg["training"]["actor_weight"] = 0
    monkeypatch.setattr(fit, "PLAN", cfg)
    with pytest.raises(ValueError):
        fit.design()


@pytest.mark.parametrize("arm", ["marginal", "anchor"])
def test_deterministic_synthetic_run_without_development_intent(arm, tmp_path):
    raw, values = data()
    panel = fit.prior.prepare(fit.join(values, arm, 3), raw)
    seed = fit.SEEDS[0]
    state = []
    for i in range(2):
        raw["y"][~raw["train"]] = i + 200
        path = tmp_path / f"{i}.npz"
        labels = fit.targets(raw, arm, seed)
        fit.learn(panel, labels, arm, seed, path, {}, MINI)
        with np.load(path, allow_pickle=False) as x:
            state.append(dict(x))
        with pytest.raises(ValueError):
            fit.learn(panel, labels, arm, seed, path, {}, MINI)
    assert all(np.array_equal(v, state[1][k]) for k, v in state[0].items())
