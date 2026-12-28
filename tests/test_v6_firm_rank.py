import numpy as np
import pytest

from scripts import v6_firm_rank as rank


def contrasts(n=24):
    rng = np.random.default_rng(7061)
    z = rng.standard_normal((n, 7))
    x = np.repeat(z, 2, axis=0)
    x[::2, 0] += 3
    x[1::2, 0] -= 3
    return x, np.arange(2 * n).reshape(-1, 2)


def test_single_turn_ridge_matches_primal_solution_with_train_only_scaling():
    x, pairs = contrasts()
    x[:, 2] = 37
    state = rank.fit([x], pairs)
    scale = x.std(0).clip(min=1e-5)
    a = (x - x.mean(0)) / scale / np.sqrt(x.shape[1])
    d = a[::2] - a[1::2]
    w = np.linalg.solve(d.T @ d + 0.01 * len(pairs) * np.eye(len(scale)), 2 * d.sum(0))
    pred = rank.predict([x], state)
    assert pred == pytest.approx(a @ w, abs=1e-9)
    assert rank.predict([x[:1]], state)[0] == pytest.approx(pred[0], abs=1e-10)
    assert rank.predict([x + 8], state)[::2] - rank.predict([x + 8], state)[1::2] == pytest.approx(
        pred[::2] - pred[1::2]
    )
    assert rank.posterior(pred).shape == (48, 2)
    assert np.allclose(rank.posterior(pred).sum(1), 1)
    assert rank.posterior(np.array([1e4, -1e4, 0])).tolist() == [[1, 0], [0, 1], [0.5, 0.5]]


def test_balanced_swap_cancels_synthetic_direction_and_leaves_x_intact():
    x, pairs = contrasts()
    backup = pairs.copy()
    signs = rank.orientation()
    assert np.array_equal(signs, rank.orientation())
    assert np.count_nonzero(signs < 0) == 12
    state = rank.fit([x], pairs, randomized=True)
    out = rank.predict([x], state)
    assert np.allclose(out, 0)
    assert np.array_equal(backup, pairs)


def test_width_neutral_fusion():
    x, indices = contrasts()
    a = rank.fit([x], indices)
    b = rank.fit([x, np.tile(x, (1, 37))], indices)
    assert np.allclose(rank.predict([x], a), rank.predict([x, np.tile(x, (1, 37))], b))
    with pytest.raises(ValueError):
        rank.predict([x, x], b)
    with pytest.raises(ValueError):
        rank.predict([x], b)


@pytest.mark.parametrize(
    "kind",
    ["missing", "overlap", "float", "extra", "negative", "reused", "nan", "oneclass", "constant"],
)
def test_refuse_incomplete_training(kind):
    x, p = contrasts()
    match kind:
        case "missing":
            p = p[:-1]
        case "overlap":
            p[-1, 0] = p[0, 0]
        case "float":
            p = p.astype(float)
        case "extra":
            x = np.vstack((x, x[:1]))
        case "negative":
            p[0, 0] = -1
        case "reused":
            p[1] = p[0]
        case "nan":
            x[2, 2] = np.nan
        case "oneclass":
            p = p[:, 0]
        case "constant":
            x = x[:, :0]
    with pytest.raises(ValueError):
        rank.fit([x], p)


def test_exact_script_cluster_sign_flip_reuses_both_slots():
    x, p = contrasts(16)
    groups = np.tile(np.arange(8), 2)
    out = rank.metrics(x[:, 0], p, groups)
    assert out["direction"] == out["both"] == 16 and out["individual"] == 32
    assert out["reversed"] == out["ties"] == 0
    assert rank.paired_test(x[:, 0], -x[:, 0], p, groups)["one_sided"] == 1 / 256
    assert rank.paired_test(x[:, 0], x[:, 0], p, groups)["one_sided"] == 1
    neutral = rank.metrics(np.zeros(32), p, groups)
    assert neutral["ties"] == 16 and neutral["both"] == neutral["individual"] == 0
    assert neutral["brier"] == 0.25
    assert rank.metrics(-x[:, 0], p, groups)["reversed"] == 16
    with pytest.raises(ValueError):
        rank.paired_test(x[:, 0], -x[:, 0], p, groups * 0)


def test_override_denominators_do_not_hide_failure():
    main = {"direction": 14, "both": 11}
    controls = {k: {"direction": 12, "both": 7} for k in rank.COMPARATORS}
    panel = controls | {rank.PRIMARY: main}
    assert rank.gate(panel, 2, True)
    assert not rank.gate(panel, 2, False)
    assert not rank.gate(panel, 1, True)
    panel["contour"]["direction"] = 13
    assert not rank.gate(panel, 2, True)
    with pytest.raises(ValueError):
        rank.gate({rank.PRIMARY: main}, 2, True)
