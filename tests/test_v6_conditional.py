import numpy as np
import pytest
import torch

from scripts import v6_conditional as study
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


@pytest.mark.parametrize("arm", ["wide", "calm", "surprise", "marginal"])
def test_fitted_probabilities_replay_and_include_conditional_votes(tmp_path, arm):
    cfg = config()
    x, raw = panel()
    raw["votes"][33] = np.eye(8)[6]
    raw["votes"][18] = np.eye(8)[7]
    data = fit.prepare(fit.concatenate(x, "wide", 4), raw)
    meta = {"seed": 15, "arm": arm}
    cases = []
    for repeat in range(2):
        path = tmp_path / f"toy{repeat}.npz"
        study.learn(data, path, meta, cfg)
        model, stats = study.restore(path, meta, cfg)
        assert model.mode == study.PLAN["arms"][arm][1]
        fit.audit(model, data, stats)
        cases.append((stats, model))
        with pytest.raises(ValueError):
            study.restore(path, meta | {"arm": "small"}, cfg)
        with pytest.raises(ValueError):
            study.learn(data, path, meta, cfg)
    assert cases[0][0] == cases[1][0]
    for a, b in zip(cases[0][1].parameters(), cases[1][1].parameters(), strict=True):
        assert torch.equal(a, b)
    out = fit.validation(cases[0][1], data.dev.x, fit.references(data))
    torch.testing.assert_close(out.exp().sum(-1), torch.ones_like(out[..., 0]))


def test_cases_cannot_change_mode_power_or_seed(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "ROOT", tmp_path)
    path, details = study.case("continued", 1, fit.SEEDS[2], {"version": 1})
    assert path.parent == tmp_path / "heads"
    assert details["arm"] == "continued" and details["view"] == "continued"
    assert details["mode"] == "nested" and details["power"] == 0.25
    for args in (("other", 0, fit.SEEDS[0]), ("calm", 2, fit.SEEDS[0]), ("calm", 1, 57)):
        with pytest.raises(ValueError):
            study.case(*args, {})


def test_capture_requires_all_three_seeds_and_identical_replay(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "ROOT", tmp_path)
    x, raw = panel()
    cfg = config()
    record = study.fit_arm("speech", [x, x], raw, {}, True, cfg)
    assert record == study.fit_arm("speech", [x, x], raw, {}, False, cfg)
    assert record["selected"] == 0
    start = np.full((2, 48, fit.ref.HISTORY), -1, dtype=np.int32)
    history = {"self": start, "foreign": start.copy()}
    scores = study.predict("speech", x, history, record, {}, cfg)
    assert scores.shape == (3, 4, 2, 48, 8)
    np.testing.assert_array_equal(scores[:, 0], scores[:, 2])
    assert np.isfinite(scores).all()
    with pytest.raises(ValueError):
        study.predict("speech", x, history, record | {"selected": 1}, {}, cfg)
    record["cases"][0][0]["file"] = "bad"
    with pytest.raises(ValueError):
        study.predict("speech", x, history, record, {}, cfg)
    record["cases"][0].pop()
    with pytest.raises(ValueError):
        study.predict("speech", x, history, record, {}, cfg)


def test_unmodified_receipts_match_protocol():
    assert study.design()["plan"] == study.pool.sha(study.SPEC)


def test_all_or_nothing_checkpoint_roundtrip(tmp_path):
    z = np.arange(2 * 3 * 4 * 8, dtype=np.float32).reshape(2, 3, 4, 8)
    path = tmp_path / "roundtrip.npz"
    stamp = {"name": "sample"}
    with pytest.raises(ValueError):
        study.packet(path, stamp, z, False)
    record = study.packet(path, stamp, z, True)
    assert record == study.packet(path, stamp, z.copy(), False)
    assert record["shape"] == list(z.shape)
    with pytest.raises(ValueError):
        study.packet(path, stamp, z[..., ::-1], True)
    with pytest.raises(ValueError):
        study.packet(path, {"name": "other"}, z, False)


def test_unregistered_panel_refused():
    with pytest.raises(ValueError):
        study.path_for("wide", "unknown")
    with pytest.raises(ValueError):
        study.path_for("new", "morgan")
