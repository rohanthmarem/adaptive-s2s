from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_pragsim

    return v6_pragsim


def test_blind_pair_keys_require_the_same_reader_source_and_session(study):
    base = {"reader": "a", "session": "EN1", "seed": "seedA", "method": 1, "rating": 3}
    other = dict(base, method=5, rating=4)
    assert study.pairs([base, other]) == [(0, 1)]
    for change in [{"reader": "b"}, {"session": "EN2"}, {"seed": "seedB"}, {"rating": 3}, {"method": 3}]:
        assert study.pairs([base, other | change]) == []
    with pytest.raises(ValueError, match="Duplicate"):
        study.pairs([base, base, other])


def test_pooling_counts_each_tick_once_including_the_tail(study):
    x = np.arange(1, 6, dtype=np.float64)[:, None]
    summary = study.summarize(x)
    assert summary.shape == (5, 1)
    assert summary[:, 0] == pytest.approx([3., np.sqrt(2), 2.5, 3.5, 3.75])
    assert np.allclose(study.summarize(x[:1]).ravel(), [1., 0., 1., 1., 1.])
    with pytest.raises(ValueError):
        study.summarize(x[:0])


def test_holdout_scorer_excludes_the_entire_recording_and_all_other_sessions(study):
    rng = np.random.default_rng(51)
    train = np.array([True] * 8 + [False] * 3)
    groups = np.array([0, 0, 1, 2, 2, 3, 4, 5, 0, 6, 7])
    y = rng.normal(size=11)
    d = rng.normal(size=(11, 12))
    out = study.transfer(d, train, y, groups)
    assert np.isnan(out[train]).all()
    assert np.isfinite(out[~train]).all()
    alternate = y.copy()
    alternate[(~train) | (groups == 0)] += 100
    d[0:2, :] += 1e6
    assert study.transfer(d, train, alternate, groups)[8] == pytest.approx(out[8])
    assert study.transfer(d, train, alternate, groups)[9] != pytest.approx(out[9])


def test_clip_control_breaks_audio_links_without_leaking_sessions(study):
    sessions = np.repeat(["EN1", "EN2", "ES"], 20)
    seed = np.tile(np.arange(5), 12)
    order = study.permute(sessions, seed)
    assert np.array_equal(np.sort(order), np.arange(len(order)))
    assert np.all(seed != seed[order])
    assert np.all(sessions == sessions[order])
    with pytest.raises(ValueError):
        study.permute(sessions, np.zeros(len(sessions)))


def test_interval_uses_paired_source_draws_and_rejects_degenerate_ratings(study):
    x = np.arange(16, dtype=float)
    g = np.repeat(np.arange(4), 4)
    stats = study.correlations(x, np.c_[x, x, -x], g, 0)
    assert stats[1]["ci95"] == pytest.approx([1, 1])
    assert stats[1]["vs_v5_ci95"] == pytest.approx([0, 0])
    assert stats[2]["vs_v5_ci95"] == pytest.approx([-2, -2])
    with pytest.raises(ValueError):
        study.correlations(np.ones_like(x), np.c_[x, -x], g, 0)


def test_same_reader_ranking_uses_judgments_not_conditions(study):
    rows = []
    for seed in range(10):
        for method, rating in [(1, 2), (5, 5)]:
            rows.append({"group": seed // 2, "session": "EN2", "seed": seed, "method": method, "reader": "a", "rating": rating})
    scores = np.array([r["rating"] for r in rows])
    stats = study.comparison(rows, {"v5": -scores, "tie": scores * 0, "new": scores}, scores)
    assert stats["sources"] == 5
    assert stats["pairs"] == 10
    assert stats["vote_for_imitation"] == 0
    assert stats["models"]["tie"]["accuracy"] == .5
    assert stats["models"]["new"]["vs_v5_ci95"] == pytest.approx([1, 1])
