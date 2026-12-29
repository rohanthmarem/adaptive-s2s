import numpy as np
import pytest

from scripts import v6_persian_score as score

IDS = np.array([0, 2, 3, 4, 5, 7], np.int64)


def sample():
    y = np.repeat(IDS, [1, 2, 1, 3, 1, 2])
    speakers = np.arange(len(y)) % 4
    x = np.zeros((3, 8, len(y), 8), np.float32)
    for i, v in enumerate(y):
        x[:, :, i, v] = 3.0
    return x, y, speakers


def test_fear_and_surprise_remain_separate_from_disgust_and_calm():
    x, y, a = sample()
    x[:, :, :, 6] = 7
    row, counts = score.analyze(x, y, a)
    assert row["uar"] == row["accuracy"] == row["wf1"] == 1
    assert row["open"] == 0
    assert row["speaker_accuracy"] == 1
    assert row["nll"] == pytest.approx(np.log(1 + 5 * np.exp(-3)))
    assert row["recall"] == [1] * 6
    assert row["seed_uar"] == [1, 1, 1]
    assert counts.shape == (4, 6, 2)
    assert counts[:, :, 0].sum() == len(y)
    np.testing.assert_array_equal(counts[:, :, 1], counts[:, :, 0])
    np.testing.assert_array_equal(np.array(row["confusion"]), np.diag([1, 2, 1, 3, 1, 2]) * 24)


def test_account_for_imbalance_and_compute_f1_before_averaging():
    x, y, a = sample()
    x[0, 0, 0, 4] = 4
    row, counts = score.analyze(x, y, a)
    assert row["uar"] == pytest.approx(1 - 1 / (6 * 24))
    assert row["accuracy"] == pytest.approx(1 - 1 / (10 * 24))
    assert row["speaker_accuracy"] == pytest.approx(1 - 1 / (3 * 4 * 24))
    assert row["wf1"] == pytest.approx((23 + (6 + 3 * 6 / 7) / 10) / 24)
    assert row["seed_uar"] == pytest.approx([1 - 1 / 48, 1, 1])
    assert row["recall"] == pytest.approx([23 / 24, 1, 1, 1, 1, 1])
    assert counts[0, 0, 1] == pytest.approx(23 / 24)
    assert row["confusion"][0][3] == 1


def test_argmax_each_replication_and_use_first_allowed_index_on_ties():
    x, y, a = sample()
    x.fill(0)
    r, _ = score.analyze(x, y, a)
    assert r["uar"] == pytest.approx(1 / 6)
    assert r["accuracy"] == pytest.approx(0.1)
    assert r["wf1"] == pytest.approx(0.1 * 2 / 11)
    assert r["nll"] == pytest.approx(np.log(6))


def test_reject_missing_classes_and_nonfinite_outputs():
    x, y, a = sample()
    for z, w, b in [
        (x, y * 0, a),
        (x[0], y, a),
        (x.astype("d"), y, a),
        (x * np.nan, y, a),
        (x, y.astype(float), a),
        (x, y, a * 2),
        (x, y, a[:-1]),
        (x, y * 2, a),
    ]:
        with pytest.raises(ValueError):
            score.analyze(z, w, b)


def test_draws_preserve_each_speaker_as_one_cluster_and_require_every_label():
    x, y, a = sample()
    _, counts = score.analyze(x, y, a)
    draws, removed = score.draws(counts[:, :, 0], 200, 153)
    assert removed > 0 and draws.shape == (200, 4)
    assert (draws.sum(axis=1) == 4).all()
    assert (draws @ counts[:, :, 0] > 0).all()
    assert (draws > 1).any()
    np.testing.assert_array_equal(draws, score.draws(counts[:, :, 0], 200, 153)[0])
    with pytest.raises(ValueError):
        score.draws(counts[:, :, 0] * 0, 200, 153)
    good = score.analyze(x, y, a)
    bad = score.analyze(x * 0, y, a)
    row = score.compare(good, bad, draws)
    assert row["delta"] == pytest.approx(5 / 6)
    assert row["interval"] == pytest.approx([5 / 6, 5 / 6])
    assert row["seed"] == pytest.approx([5 / 6] * 3)
    assert row["open"] == pytest.approx(0.9)
    assert score.passed(row)
    assert not score.passed(score.compare(bad, good, draws))
    for patch in [{"delta": 0.01999}, {"interval": [0, 1]}, {"seed": [1, 0, 1]}, {"open": -1e-6}]:
        assert not score.passed(row | patch)
