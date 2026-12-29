import numpy as np
import pytest

from adaptive_s2s import calm_history as history
from adaptive_s2s import calm_specialist as fixed


def schedule(groups, sessions=2):
    actors = np.repeat(np.arange(2), groups)
    traces = np.full((sessions, len(actors), 8), -1, np.int32)
    for d in range(sessions):
        for ids in np.split(np.arange(len(actors)), 2):
            if d % 2:
                ids = ids[::-1]
            for r, i in enumerate(ids):
                row = ids[max(0, r - 8) : r]
                traces[d, i, : len(row)] = row
    rng = np.random.default_rng(157817)
    shape = (3, sessions, len(actors), 8)
    return (
        rng.standard_normal(shape).astype("f"),
        rng.standard_normal(shape).astype("f"),
        actors,
        traces,
        np.where(traces < 0, -1, (traces + groups) % len(actors)),
    )


def test_finite_family_shift_and_controlled_odds():
    large, small, actors, own, foreign = schedule(12)
    outputs = dict(history.methods(large, small, actors, own, foreign))
    assert set(outputs) == set(history.ARMS)
    for name in ("family", "balanced"):
        assert np.array_equal(outputs[name], fixed.combine(large, small, name))
    for name in (
        "excess",
        "foreign",
        "symmetric",
        "unweighted",
        "large_only",
        "constant",
        "reverse",
    ):
        z = outputs[name]
        assert z.dtype == np.float32 and not np.shares_memory(z, large)
        np.testing.assert_array_equal(z[..., [0, 1, 2, 3, 5, 7]], large[..., [0, 1, 2, 3, 5, 7]])
        np.testing.assert_allclose(
            np.logaddexp(z[..., 6], z[..., 4]),
            np.logaddexp(large[..., 6], large[..., 4]),
            atol=7e-7,
        )
    np.testing.assert_array_equal(outputs["constant"][..., 4], outputs["constant"][..., 6])
    start = own[..., 0] < 0
    np.testing.assert_array_equal(outputs["excess"][:, start], outputs["family"][:, start])
    for seed in range(3):
        for d, i in np.ndindex(own.shape[:2]):
            idx = own[d, i]
            prev = idx[idx >= 0]
            q = np.exp(large[seed, d, prev].astype(float))
            weight = (q[:, 4] + q[:, 6]) / q.sum(1)
            raw = small[seed, d, :, 6].astype(float) - small[seed, d, :, 4]
            bias = np.average(raw[prev], weights=weight) if len(prev) else 0
            z = outputs["excess"][seed, d, i]
            assert z[6] - z[4] == pytest.approx(raw[i] - max(0, bias), abs=1e-6)
            sym = outputs["symmetric"][seed, d, i]
            assert sym[6] - sym[4] == pytest.approx(raw[i] - bias, abs=1e-6)
            reverse = outputs["reverse"][seed, d, i]
            assert reverse[6] - reverse[4] == pytest.approx(-raw[i] - max(0, bias), abs=1e-6)


def test_past_is_scoped_by_seed_actor_order_and_last_eight():
    a, b, actors, own, foreign = schedule(14)
    old = dict(history.methods(a, b, actors, own, foreign))
    b2 = b.copy()
    b2[1, 0, 2, 6] += 50
    new = dict(history.methods(a, b2, actors, own, foreign))
    diff = np.any(old["excess"] != new["excess"], axis=-1)
    assert np.all(diff[1, 0, 2:11])
    assert diff.sum() == 9
    diff = np.any(old["foreign"] != new["foreign"], axis=-1)
    assert diff[1, 0, 2] and diff[1, 0, 17:25].all() and diff.sum() == 9


def test_nonpositive_shifts_leave_odds_intact_and_softmax_survives_underflow():
    a, b, actors, own, foreign = schedule(10)
    a[..., 4] = a[..., 6] = -5000
    b[..., 6] = b[..., 4] - 10
    out = dict(history.methods(a, b, actors, own, foreign))
    assert np.array_equal(out["excess"], out["family"])
    assert np.isfinite(out["symmetric"]).all()
    b[..., 6] += 20
    test = dict(history.methods(a, b, actors, own, foreign))["excess"]
    assert np.max(np.abs(test[:, 0, 1:9, 6] - test[:, 0, 1:9, 4])) < 0.001


@pytest.mark.parametrize(
    "edit",
    [
        "identity",
        "loop",
        "mixed",
        "suffix",
        "mixed_source",
        "negative",
        "cross",
        "current",
        "hole",
        "bad_tail",
        "duplicate",
        "outofrange",
        "noninteger",
    ],
)
def test_invalid_chains_never_reach_predictions(edit):
    a, b, actors, own, foreign = schedule(11)
    if edit == "identity":
        actors = actors[:-1]
    elif edit == "loop":
        own[0, 0, 0] = 1
    elif edit == "mixed":
        own[0, 1, 0] = 11
    elif edit == "suffix":
        own[0, 10, :2] = [0, 1]
    elif edit == "mixed_source":
        foreign[0, 1, 0] = 0
    elif edit == "negative":
        own[0, 1, 1] = -2
    elif edit == "cross":
        foreign[0, 1, 0] = 45
    elif edit == "current":
        own[0, 1, 0] = 1
    elif edit == "hole":
        own[0, 2, :3] = [0, -1, 1]
    elif edit == "bad_tail":
        own[0, 10, 7] = 5
    elif edit == "duplicate":
        own[0, 2, 1] = 0
    elif edit == "outofrange":
        own[0, 1, 0] = 40
    elif edit == "noninteger":
        own = own.astype(float)
    with pytest.raises(ValueError):
        dict(history.methods(a, b, actors, own, foreign))


@pytest.mark.parametrize("k", range(6))
def test_model_shapes_and_precision_are_checked(k):
    a, b, actors, own, foreign = schedule(10)
    if k == 0:
        b[0, 1, 7, 0] = np.nan
    elif k == 1:
        a = a.astype(float)
    elif k == 2:
        b = b[:2]
    elif k == 3:
        a = a[..., :7]
    elif k == 4:
        own = own[:1]
    elif k == 5:
        a = a[:, :, :0]
    with pytest.raises(ValueError):
        dict(history.methods(a, b, actors, own, foreign))
