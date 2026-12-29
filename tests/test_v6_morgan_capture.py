import numpy as np
import pytest
import torch

from scripts import v6_morgan_capture as runner


def test_collecting_all_views_preserves_anchor_and_final_pooling():
    torch.manual_seed(725)
    ticks = np.asarray([3, 7, 1, 2, 1, 1, 4, 3, 2, 1, 3], np.int64)
    frames = np.random.default_rng(711).normal(size=(sum(ticks) * 4, 512)).astype(np.float16)

    class Context:
        def __call__(self, x, n):
            parts = torch.cat([x, x[:, :, :256]], -1)
            return parts, parts + 2, parts - 3

    expected = {}
    rows = runner.bank.sequences(frames, ticks)
    for k, name in enumerate(("early", "middle", "final")):
        states = np.concatenate([np.concatenate((x, x[:, :256]), axis=1) for x in rows]).astype("f")
        expected[name] = runner.bank.src.features.pool(states + (0, 2, -3)[k], ticks * 4)
    result = runner.layers(Context(), frames, ticks)
    assert result.keys() == expected.keys()
    for name, v in result.items():
        np.testing.assert_allclose(v, expected[name], rtol=2e-6, atol=3e-6)


def test_exact_branch_recovery():
    rng = np.random.default_rng(72841)
    arrays = {
        k: rng.normal(size=(5, v)).astype("f") for k, v in runner.views.PLAN["widths"].items()
    }
    first = runner.joined(arrays, "wide_delta")
    np.testing.assert_array_equal(
        first, runner.pool.previous.bank.join(arrays["small"], arrays["wide_delta"])
    )
    for k in ("wide_delta", "continued_delta"):
        a = runner.joined(arrays, k)
        np.testing.assert_array_equal(
            runner.pool.previous.bank.subspace(a, "first"), arrays["small"]
        )
        np.testing.assert_array_equal(runner.pool.previous.bank.subspace(a, "last"), arrays[k])
    with pytest.raises(ValueError):
        runner.joined(arrays, "early")


def test_old_and_new_histories_use_identical_axes():
    sentinel = np.arange(3 * 5 * 8 * 6 * 8, dtype=np.float32).reshape(3, 5, 8, 6, 8)
    current = runner.pool.previous.ref.CONDITIONS
    forwarded = runner.arrange(sentinel, current, 6)
    assert forwarded.shape == (3, 4, 8, 6, 8)
    for k, v in enumerate(runner.CONTROLS):
        np.testing.assert_array_equal(forwarded[:, k], sentinel[:, current.index(v)])
    with pytest.raises(ValueError):
        runner.arrange(sentinel[:2], current, 6)
    with pytest.raises(ValueError):
        runner.arrange(sentinel, ["empty"] * 5, 6)
    with pytest.raises(ValueError):
        runner.arrange(sentinel, current, 7)
    sentinel[:] = np.nan
    with pytest.raises(ValueError):
        runner.arrange(sentinel, current, 6)


def test_every_feature_has_a_fixed_width_finite_shape_and_dtype():
    views = {k: np.ones((4, v), "f") for k, v in runner.views.PLAN["widths"].items()}
    runner.validate(views, 4)
    for bad in (
        views | {"labels": np.ones(4)},
        views | {"final": np.ones((4, 640), "f")},
        views | {"small": np.ones((4, 640))},
        views | {"wide_delta": np.full((4, 640), np.nan, "f")},
    ):
        with pytest.raises(ValueError):
            runner.validate(bad, 4)
    with pytest.raises(ValueError):
        runner.validate(views, 2)


def test_snapshot_is_frozen_and_temperature_applied():
    assert len(runner.model_names()) == 8
    assert set(runner.CONTROLS) == {"self", "empty", "foreign", "repeated_current"}
    assert runner.views.CFG["names"] == list(runner.CONTROLS)
