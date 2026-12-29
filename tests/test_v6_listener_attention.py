import numpy as np
import pytest
import torch

from scripts import v6_listener_attention as fit


def panel():
    rng = np.random.default_rng(324)
    classes = np.repeat([6, 7, 8], 16).astype(np.int32)
    train = np.tile(np.arange(16) < 12, 3)
    actor = np.arange(48) // 4
    votes = np.eye(8, dtype=np.float32)[np.arange(48) % 5] * 0.8
    votes[:, 1] += 0.2
    history = fit.ref.schedules(classes[~train], actor[~train], [4, 8])
    ticks = rng.integers(1, 9, 48, dtype=np.int64)
    x = rng.normal(size=(ticks.sum(), 192)).astype(np.float32)
    raw = {
        "classes": classes,
        "votes": votes,
        "actor": actor,
        "history": history,
        "train": train,
        "ticks": ticks,
    }
    return x, ticks, raw


def test_selected_utterances_are_complete_and_zero_padded_without_neighbor_frames():
    x, ticks, _ = panel()
    bank = fit.Frames(x, ticks)
    ids = torch.tensor([47, 2, 3, 0, 3])
    chunk, n = bank.batch(ids)
    assert n.tolist() == ticks[ids].tolist()
    assert chunk.shape == (len(ids), int(n.max()), 192)
    for row, k in zip(chunk, ids.tolist(), strict=True):
        start = ticks[:k].sum()
        np.testing.assert_array_equal(row[: ticks[k]].numpy(), x[start : start + ticks[k]])
        assert not row[ticks[k] :].count_nonzero()
    for seq, lens in (
        (x, ticks[:-1]),
        (x[:-1], ticks),
        (x.astype(np.float16), ticks),
        (x, ticks.astype(float)),
        (x, -ticks),
    ):
        with pytest.raises(ValueError):
            fit.Frames(seq, lens)
    for bad in ([-1], [48], []):
        with pytest.raises(ValueError):
            bank.batch(torch.tensor(bad))


def test_statistics_are_training_only_and_treat_short_clips_equally():
    x, ticks, raw = panel()
    group = fit.prepare(fit.Frames(x, ticks), raw)
    mask = raw["train"]
    modified = x.copy()
    modified[np.repeat(~mask, ticks)] += 41
    other = fit.prepare(fit.Frames(modified, ticks), raw)
    for k in ("mean", "std"):
        np.testing.assert_array_equal(getattr(group.data, k), getattr(other.data, k))
    torch.testing.assert_close(group.data.train.x, other.data.train.x, rtol=0, atol=0)
    assert not torch.equal(other.data.dev.x, group.data.dev.x)
    expected = []
    for v in np.split(x.astype(np.float64), ticks.cumsum()[:-1]):
        expected.append(np.r_[v.mean(0), np.sqrt(v.var(0) + 1e-5)])
    expected = np.array(expected)
    np.testing.assert_allclose(group.data.mean, expected[mask].mean(0), rtol=0, atol=1e-6)
    np.testing.assert_allclose(group.data.std, expected[mask].std(0), rtol=0, atol=1e-6)
    with pytest.raises(ValueError):
        fit.prepare(fit.Frames(x, ticks), raw | {"ticks": ticks[::-1]})


@pytest.mark.parametrize("arm", ["wide", "uniform", "random", "small"])
def test_locked_head_matches_online_and_reloaded_validation(tmp_path, arm):
    x, ticks, raw = panel()
    features = fit.Frames(fit.frames.select(x, arm), ticks)
    tr = fit.prepare(features, raw)
    seed = fit.SEEDS[0]
    cfg = fit.CFG | {"epochs": 2, "batch": 8}
    path = tmp_path / "one.npz"
    meta = {"arm": arm, "seed": seed}
    fit.learn(tr, seed, path, meta, cfg)
    model, stats = fit.restore(path, meta, cfg)
    assert model.mode == fit.PLAN["arms"][arm][-1]
    assert stats["epoch"] == 1 + int(np.argmin(stats["trace"]))
    assert 0.25 <= stats["inverse_temperature"] <= 3
    audit = fit.audit(model, tr, stats)
    assert audit["clips"] == 12
    assert max(audit["summary_gap"], audit["logit_gap"]) <= 2e-4
    with pytest.raises(ValueError):
        fit.audit(model, tr, stats | {"inverse_temperature": stats["inverse_temperature"] + 0.01})
    with pytest.raises(ValueError):
        fit.learn(tr, seed, path, meta, cfg)
    with pytest.raises(ValueError):
        fit.restore(path, meta | {"arm": "unknown"}, cfg)
    torch.manual_seed(seed)
    original = fit.attention.FrameAttention(192, model.mode)
    same = all(
        torch.equal(a, b)
        for a, b in zip(original.scorer.parameters(), model.scorer.parameters(), strict=True)
    )
    assert same == (model.mode != "learned")
    if arm == "wide":
        repeat = tmp_path / "two.npz"
        fit.learn(tr, seed, repeat, meta, cfg)
        again, score = fit.restore(repeat, meta, cfg)
        assert stats == score
        for k, v in again.state_dict().items():
            torch.testing.assert_close(v, model.state_dict()[k], atol=0, rtol=0)


def test_history_interventions_use_only_the_prescribed_past():
    x, ticks, _ = panel()
    model = fit.attention.FrameAttention(192, "learned").eval()
    h = np.full((2, 48, fit.ref.HISTORY), -1, np.int32)
    h[0, 2, 0] = 1
    h[1, 2, 0] = 0
    part = {"self": h, "foreign": h[::-1].copy()}
    out = fit.estimate(model, fit.Frames(x, ticks), part, 1.0)
    assert list(out) == fit.NAMES
    assert out["self"].shape == (2, 48, 8)
    np.testing.assert_array_equal(out["foreign"], out["self"][::-1])
    np.testing.assert_array_equal(out["self"][:, 0], out["empty"][:, 0])
    assert not np.array_equal(out["self"][0, 2], out["self"][1, 2])
    changed = x.copy()
    changed[ticks[:3].sum() :] *= -8
    comparison = fit.estimate(model, fit.Frames(changed, ticks), part, 1.0)
    for name in out:
        np.testing.assert_array_equal(comparison[name][:, :3], out[name][:, :3])
    for wrong in (h[:1], h + 1, h.astype(float)):
        with pytest.raises(ValueError):
            fit.estimate(model, fit.Frames(x, ticks), part | {"self": wrong}, 1.0)


def test_frozen_registration_rejects_training_or_unlisted_arm(monkeypatch, tmp_path):
    fake = tmp_path / "locked.json"
    fake.touch()
    monkeypatch.setattr(fit.frames, "FIT", fake)
    for arm in ("random", "misspelled"):
        with pytest.raises(ValueError):
            fit.training(arm)
