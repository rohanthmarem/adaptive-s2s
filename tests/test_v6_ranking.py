from pathlib import Path

import numpy as np


def test_locked_axis_survives_a_better_development_fit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v6_ranking import fusion, matched_projection

    labels = np.array(["B", "A", "B", "A", "B", "A"])
    old = np.array([-2, 2, 1, -1, -3, 3], np.float32)
    new = np.array([-1, 1, -2, 2, 1, -1], np.float32)
    train, valid = np.array([0, 1]), np.array([2, 3])
    assert fusion(old, new, labels, train, valid)[1]["weight"] > 0
    result, recipe = fusion(old, new, labels, train, valid, retain_base=True)
    np.testing.assert_array_equal(result, old)
    ids = np.arange(12).reshape(-1, 2)
    x = np.ones((12, 4))
    params = matched_projection(np.stack((old, -old), 1), x, ids, train, np.ones(4), recipe)
    assert params["base"] == 1 and params["bias"] == 0 and not params["direction"].any()


def test_rank_mix_cannot_select_on_test_directions(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v6_ranking import fusion

    labels = np.array(["B", "A", "B", "A", "B", "A"])
    old = np.array([-1, 1, 1, -1, -3, 3], np.float32)
    new = np.array([-2, 2, -3, 3, 1, -1], np.float32)
    train, valid = np.array([0, 1]), np.array([2, 3])
    _, before = fusion(old, new, labels, train, valid)
    new[4:] *= -2000
    labels[4:] = ["A", "B"]
    _, after = fusion(old, new, labels, train, valid)
    assert before == after
    assert before["validation_auc"] == 1.0


def test_turn_projection_preserves_training_scale_and_order_without_using_future_turns(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v6_ranking import matched_projection

    rng = np.random.default_rng(1)
    x = rng.normal(size=(10, 4))
    old = rng.normal(size=(5, 2)) - 2
    train = np.array([0, 1, 2])
    ids = np.arange(10).reshape(5, 2)
    direction = rng.normal(size=4)
    settings = {"weight": 0.25, "scale": 2}
    params = matched_projection(old, x, ids, train, direction, settings)
    scores = old * params["base"] + x[ids] @ params["direction"].numpy() + params["bias"]
    raw = old * 0.75 + (x[ids] @ direction) * 0.5
    np.testing.assert_array_equal(np.argsort(np.diff(scores).ravel()), np.argsort(np.diff(raw).ravel()))
    np.testing.assert_allclose(scores[train].mean(), old[train].mean(), rtol=1e-6)
    np.testing.assert_allclose(scores[train].std(), old[train].std(), rtol=1e-6)
    old[3:] *= 1e3
    x[6:] *= -1e6
    later = matched_projection(old, x, ids, train, direction, settings)
    np.testing.assert_array_equal(later["direction"], params["direction"])
    assert later["base"] == params["base"] and later["bias"] == params["bias"]


def test_score_reuse_is_bound_to_model_dataset_pairs_and_values(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_ranking as rank

    pairs = [{"pair_id": "a", "speaker": "01"}, {"pair_id": "b", "speaker": "02"}]
    data = np.arange(8, dtype=np.float32).reshape(2, 2, 2)
    checkpoints = {rank.BASELINE: "before", rank.V5: "model", rank.V4: "old"}
    seen = []

    def compute(rows):
        seen.append(rows)
        return data.copy() + len(seen)

    monkeypatch.setattr(rank, "baseline", compute)
    monkeypatch.setattr(rank, "digest", lambda path: checkpoints[path])
    for offset, batch in [(1, pairs), (1, pairs), (2, pairs[::-1]), (3, [pairs[1], {**pairs[0], "speaker": "03"}])]:
        np.testing.assert_array_equal(rank.baseline_scores(batch, tmp_path), data + offset)
    for i, path in enumerate(tuple(checkpoints), 4):
        checkpoints[path] += "_v2"
        np.testing.assert_array_equal(rank.baseline_scores(pairs, tmp_path), data + i)
    assert len(seen) == 6
    cache = tmp_path / "base_scores.npz"
    with np.load(cache) as f:
        fields = dict(f)
    fields["scores"] *= -1
    np.savez(cache, **fields)
    np.testing.assert_array_equal(rank.baseline_scores(pairs, tmp_path), data + 7)
