import numpy as np
import pytest
from scipy.special import softmax

from scripts import v6_mandarin_score as score


def panel():
    votes = np.array(
        [
            [0.65, 0.35, 0, 0, 0, 0, 0],
            [0.05, 0.95, 0, 0, 0, 0, 0],
            [0, 0.5, 0.5, 0, 0, 0, 0],
            [0, 0, 0, 0, 1.0, 0, 0],
        ]
    )
    pairs = np.array([[0, 1, 0, 1]], np.int64)
    x = np.zeros((3, 8, 4, 8), np.float32)
    x[:, :, 0, 0] = 5
    x[:, :, 1, 1] = 3
    x[:, :, 2, 0] = 3
    x[:, :, 3, 6] = 4
    return votes, pairs, x


def test_seven_axes_exactly_conserve_neutral_mass():
    raw = np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]])
    p = softmax(raw, axis=-1)
    q = np.exp(score.recode(raw))
    np.testing.assert_allclose(q.sum(-1), 1.0)
    np.testing.assert_allclose(q[0, 4], p[0, 4] + p[0, 6])
    np.testing.assert_allclose(q[0, 6], p[0, 7])


def test_large_logits_stay_finite():
    x = np.array([[1e20, -1e20, 0, 1e9, 9e10, 0, 1e18, 1e15]], np.float32)
    assert np.isfinite(score.recode(x)).all()


def test_partial_votes_and_strict_majority():
    p, c, x = panel()
    metrics = score.measure(p, c, x)
    assert metrics["majority"].shape == (3, 4)
    assert np.isnan(metrics["majority"][:, 2]).all()
    assert (metrics["majority"][:, [0, 1, 3]] == 1).all()
    np.testing.assert_allclose(metrics["expected_correct"][0], [0.65, 0.95, 0, 1])
    for k in ("both_correct", "pair_assignment"):
        np.testing.assert_array_equal(metrics[k], np.ones((3, 1)))
    np.testing.assert_array_equal(metrics["pair_reversed"], np.zeros((3, 1)))
    np.testing.assert_allclose(metrics["vote_ce"][0], -(score.recode(x[0, 0]) * p).sum(1))


def test_pair_contrast_uses_strict_inequality_and_margins():
    p, c, x = panel()
    x[:, :, [0, 1]] = x[:, :, [1, 0]]
    x[1, :, :2] = 0
    x[2, :, :2] = 0
    x[2, :, 0, 0] = 5
    x[2, :, 1, 0] = 3
    y = score.measure(p, c, x)
    np.testing.assert_array_equal(y["pair_assignment"][:, 0], [0, 0, 1])
    np.testing.assert_array_equal(y["pair_reversed"][:, 0], [1, 0, 0])
    np.testing.assert_array_equal(y["both_correct"][:, 0], [0, 0, 0])


def test_loss_before_draw_and_seed_averaging():
    p, c, x = panel()
    x[1, 0, 0, 0] = -30
    v = score.measure(p, c, x)["vote_ce"]
    assert v[1, 0] > v[0, 0]
    assert v[0, 0] == v[2, 0]
    assert v[1, 0] > -(score.recode(x[1].mean(0)) * p).sum(1)[0]


@pytest.mark.parametrize(
    "bad",
    [
        "n",
        "type",
        "negative",
        "row",
        "keys",
        "nan",
        "tie",
        "duplicate",
        "disagree",
        "label",
        "fewer",
        "clock",
        "precision",
        "inf",
    ],
)
def test_invalid_panel(bad):
    p, c, x = panel()
    if bad == "n":
        p = p[:3]
    if bad == "type":
        p = p.astype(int)
    if bad == "negative":
        p[0, 0] += 1
        p[0, 1] -= 1
    if bad == "row":
        p[1] = 0
    if bad == "keys":
        c = c.astype(float)
    if bad == "nan":
        p[2, 0] = np.nan
    if bad == "tie":
        c[0] = [0, 2, 0, 1]
    if bad == "duplicate":
        c = np.vstack([c, c])
    if bad == "disagree":
        c[0, 2] = 1
    if bad == "label":
        c[0, 3] = 8
    if bad == "fewer":
        x = x[:2]
    if bad == "clock":
        x = x[:, :7]
    if bad == "precision":
        x = x.astype(float)
    if bad == "inf":
        x[0, 0, 0, 0] = np.inf
    with pytest.raises(ValueError):
        score.measure(p, c, x)


def evidence():
    return {
        "vote_ce": {
            "delta": -0.02,
            "ci": [-0.03, -0.01],
            "crossed_ci": [-0.04, -0.001],
            "sign_p": 0.03125,
            "seeds": [-0.01, -0.02, -0.03],
        },
        "majority": {"delta": 0.0},
    }


def test_all_conditions_required():
    assert score.passed(evidence())


@pytest.mark.parametrize(
    "k,x",
    [
        ("delta", -0.0199),
        ("ci", [-0.07, 0]),
        ("crossed_ci", [-0.03, 0.001]),
        ("sign_p", 0.06),
        ("seeds", [-0.1, -0.02, 0]),
        ("seeds", [-0.01, -0.02]),
        ("seeds", [-0.02, -0.02, np.nan]),
    ],
)
def test_no_gate_retarget(k, x):
    r = evidence()
    r["vote_ce"][k] = x
    assert not score.passed(r)


def test_no_acceptance_after_majority_loss():
    r = evidence()
    r["majority"]["delta"] = -0.00001
    assert not score.passed(r)


def test_actor_weighting_and_paired_bootstrap():
    actors = np.repeat(np.arange(6), np.arange(10, 16))
    lines = np.concatenate([np.arange(10 + i) for i in range(6)])
    design = score.ratings.Design(actors, lines, 1000, 22)
    a = np.repeat(actors[None, :], 3, axis=0).astype(float)
    b = a + 0.12
    card = score.effect(a, b, design)
    assert card["delta"] == pytest.approx(-0.12)
    np.testing.assert_allclose(card["seeds"], [-0.12] * 3)
    np.testing.assert_allclose(card["crossed_ci"], [-0.12] * 2)
    assert design.mean(a[0]) == 2.5
    assert np.mean(a) != 2.5


def test_too_few_crossed_script_draws_do_not_report_an_interval():
    actors = np.repeat(np.arange(6), np.arange(2, 8))
    lines = np.concatenate([np.arange(2 + i) for i in range(6)])
    design = score.ratings.Design(actors, lines, 1000, 22)
    x = np.broadcast_to(actors, (3, len(actors))).astype(float)
    with pytest.raises(ValueError, match="Too few supported crossed resamples"):
        score.effect(x, x + 0.12, design)


def first_fixture():
    p, _, x = panel()
    p = np.tile(p, (2, 1))
    part = {"actors": np.repeat(np.arange(2), 4), "rounds": np.tile(np.arange(4), (8, 2))}
    controls = np.repeat(np.tile(x, (1, 1, 2, 1))[:, None], 4, axis=1)
    return p, controls, part


def test_first_turn_controls_aggregate_eight_randomized_starts_per_actor():
    votes, bank, part = first_fixture()
    bank[:, 3, :, :, 0] -= 6
    rows = score.first_turn(votes, bank, part)
    assert rows["turns_per_seed"] == 16
    assert rows["majority_turns"] == 16
    assert rows["unique_recordings"] == 2
    assert rows["self_foreign_empty_exact"]
    assert rows["majority"] == 1.0
    assert rows["expected_correct"] == pytest.approx(0.65)
    np.testing.assert_allclose(rows["vote_ce"], -score.recode(bank[0, 0, 0, 0]) @ votes[0])


@pytest.mark.parametrize("fault", ["foreign", "self", "missing", "double", "orders", "actor"])
def test_first_turn_cannot_peek_or_reassign_starts(fault):
    votes, bank, part = first_fixture()
    if fault in ("self", "foreign"):
        bank[1, int(fault == "foreign"), 0, 4, 0] += 1
    if fault == "missing":
        part["rounds"][1, 0] = 1
    if fault == "double":
        part["rounds"][3, 2] = 0
    if fault == "orders":
        part["rounds"] = part["rounds"][:-1]
    if fault == "actor":
        part["actors"][0] = 1
    with pytest.raises(ValueError):
        score.first_turn(votes, bank, part)
