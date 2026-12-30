import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import v6_acts_cue as cue
from scripts.v6_tone_memory_data import Inventory, Recording
from scripts.v6_tone_memory_inputs import Bank


def bank():
    actors = tuple(f"{1000 + i}" for i in range(15))
    rng = np.random.default_rng(28)
    probes = []
    values = []
    for actor in actors:
        for script in ("TAI", "MTI"):
            utterance = rng.normal(0, 0.3, (5, 192))
            for voice in ("NEU", "SAD"):
                probes.append(Recording(actor, script, voice, len(probes), 18))
                vector = utterance + rng.normal(0, 0.1, (5, 192))
                vector[-1] += 2 if voice == "SAD" else -2
                values.append(vector)
    return Bank(
        Inventory("development", actors, tuple(probes), (), ()),
        np.array(values, np.float32),
        np.empty((0, 5, 192), np.float32),
        np.zeros(len(probes), np.int8),
    )


@pytest.fixture(scope="module")
def fitted():
    b = bank()
    return b, cue.fit(b)


def test_signal_is_single_utterance_and_views_are_nested(fitted):
    b, model = fitted
    pred = cue.predict(model, b.views)
    assert set(pred) == {"matched", "small", "wide", "shuffled"}
    for prob in pred.values():
        assert prob.shape == (60,) and prob.dtype == np.float32
        assert np.all((prob >= 0) & (prob <= 1))
    assert pred["matched"][::2].max() < 0.1
    assert pred["matched"][1::2].min() > 0.9
    isolated = cue.predict(model, b.views[3:4])
    x = b.views.copy()
    x[3, -1] *= -1
    flipped = cue.predict(model, x)
    for arm in pred:
        assert pred[arm][3] == isolated[arm][0]
        np.testing.assert_array_equal(pred[arm][4:], flipped[arm][4:])
    assert flipped["matched"][3] < 0.1
    for arm in ("small", "wide"):
        np.testing.assert_array_equal(pred[arm], flipped[arm])


def test_ignores_codes_priors_and_physical_order(fitted):
    b, model = fitted
    p = np.random.default_rng(19).permutation(len(b.views))
    inv = dataclasses.replace(
        b.inventory, probes=tuple(b.inventory.probes[i] for i in p)
    )
    test_model = cue.fit(SimpleNamespace(inventory=inv, views=b.views[p]))
    assert set(test_model) == set(model)
    for k in model:
        assert model[k].dtype == np.float64 and np.array_equal(model[k], test_model[k])


def test_ridge_matches_primal_pair_objective():
    x = np.random.default_rng(0).normal(size=(10, 5))
    y = np.tile([-1.0, 1.0], 5)
    center, weight = cue._ridge(x, y)
    z = (x - x.mean(axis=0)) / np.sqrt(5)
    a = np.vstack((z, (z[1::2] - z[::2]) / np.sqrt(2)))
    t = np.r_[y, (y[1::2] - y[::2]) / np.sqrt(2)]
    target = np.linalg.solve(a.T @ a + 2 * np.eye(5), a.T @ t)
    np.testing.assert_allclose(center, x.mean(axis=0))
    np.testing.assert_allclose(weight, target / np.sqrt(5), rtol=1e-12, atol=1e-12)


def test_scale_nonnegative_and_recovers_optimum():
    assert cue._temperature(np.ones(8), -np.ones(8)) == 0
    assert cue._temperature(np.ones(8), np.ones(8)) == 32
    assert cue._temperature(np.zeros(8), np.ones(8)) == 0
    assert cue._temperature(
        np.ones(4), np.array([1.0, 1.0, 1.0, -1.0])
    ) == pytest.approx(np.log(3))


def test_crossfit_held_actor_labels_never_affect_that_fold():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(20, 6))
    fold = np.repeat(np.arange(10) % 5, 2)
    y = np.tile([-1.0, 1.0], 10)
    before = cue._crossfit(x, y, fold)
    y[fold == 2] *= -1
    after = cue._crossfit(x, y, fold)
    np.testing.assert_array_equal(before[fold == 2], after[fold == 2])
    assert not np.array_equal(before, after)


@pytest.mark.parametrize(
    "change",
    [
        "held",
        "duplicate",
        "incomplete",
        "script",
        "actor",
        "empty",
        "no_folds",
        "shape",
        "nan",
    ],
)
def test_training_boundary(change):
    b = bank()
    i = b.inventory
    records = list(i.probes)
    x = b.views.copy()
    if change == "held":
        i = dataclasses.replace(i, split="cremad")
    if change == "duplicate":
        records[0] = records[1]
    if change == "incomplete":
        records = records[1:]
        x = x[1:]
    if change == "script":
        records[0] = dataclasses.replace(records[0], script="ITH")
    if change == "actor":
        records[0] = dataclasses.replace(records[0], actor="fake")
    if change == "empty":
        records = []
        x = x[:0]
    if change == "no_folds":
        records = records[:16]
        x = x[:16]
    if change == "shape":
        x = x[:, :, ::2]
    if change == "nan":
        x[0, 0, 1] = np.nan
    with pytest.raises(ValueError):
        cue.fit(
            SimpleNamespace(
                inventory=dataclasses.replace(i, probes=tuple(records)), views=x
            )
        )


@pytest.mark.parametrize(
    "change",
    ["missing", "wrong_shape", "extra", "nonfinite", "dtype", "negative", "over"],
)
def test_state_fails_closed(change, fitted):
    b, model = fitted
    state = {k: v.copy() for k, v in model.items()}
    key = "wide_scale"
    if change == "missing":
        del state[key]
    if change == "wrong_shape":
        state[key] = np.ones(2)
    if change == "extra":
        state["actor"] = np.ones(2)
    if change == "nonfinite":
        state[key].fill(np.nan)
    if change == "dtype":
        state[key] = state[key].astype(np.float32)
    if change == "negative":
        state[key].fill(-0.1)
    if change == "over":
        state[key].fill(32.1)
    with pytest.raises(ValueError):
        cue.predict(state, b.views)


def test_prediction_input_validation(fitted):
    b, state = fitted
    for x in (
        b.views[:0],
        b.views.tolist(),
        b.views.astype(np.float64),
        b.views[:, 1:],
        np.full_like(b.views, np.inf),
    ):
        with pytest.raises(ValueError):
            cue.predict(state, x)
