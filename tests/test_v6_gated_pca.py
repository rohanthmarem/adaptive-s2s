import numpy as np
import pytest

from adaptive_s2s import speaker_views as sv
from scripts import v6_gated_pca as pca


def examples():
    x = np.random.default_rng(30).normal(size=(28, 9)).astype(np.float32)
    train = np.arange(len(x)) % 4 != 0
    return x, train


def test_train_only_basis_and_exact_old_transform(tmp_path):
    x, train = examples()
    path = tmp_path / "a.npz"
    basis, sha = pca.basis(path, x, train, {"branch": "wf8"}, True, 6)
    original = sv.fit_projection(x, train, 6)
    for field, expected in zip(basis, original, strict=True):
        np.testing.assert_array_equal(field, expected)
    test = x.copy()
    test[~train] *= 500
    frozen, digest = pca.basis(path, test, train, {"branch": "wf8"}, False, 6)
    assert digest == sha
    for power in [0, 0.25]:
        values = pca.reduce(frozen, test, power, 5)
        np.testing.assert_allclose(values, sv.project(original, test, power), atol=2e-6)
        np.testing.assert_array_equal(values[train], pca.reduce(basis, x, power, 5)[train])


@pytest.mark.parametrize(
    "change", ["values", "order", "mask", "stamp", "truncated", "rank", "missing"]
)
def test_projection_cannot_be_silently_refit(tmp_path, change):
    x, train = examples()
    path = tmp_path / "a.npz"
    meta = {"source": "first"}
    rank = 6
    pca.basis(path, x, train, meta, True, rank)
    if change == "values":
        x[train] += 1
    if change == "order":
        x = x[::-1]
    if change == "mask":
        train = ~train
    if change == "stamp":
        meta["source"] = "other"
    if change == "truncated":
        path.write_bytes(path.read_bytes()[:16])
    if change == "rank":
        rank -= 1
    if change == "missing":
        path.unlink()
    with pytest.raises(ValueError):
        pca.basis(path, x, train, meta, True, rank)


def test_concatenate_respects_registered_order_and_repetition():
    views = {k: np.full((3, 2), j, np.float32) for j, k in enumerate(pca.pool.WIDTHS)}
    for key, sequence in pca.pool.PLAN["views"].items():
        joined = pca.join(views, key, 2)
        np.testing.assert_array_equal(joined, np.hstack([views[name] for name in sequence]))
    for bad in [
        {"small": views["small"]},
        views | {"wf4": views["wf4"].astype(np.float64)},
        views | {"wf8": views["wf8"][:2]},
        views | {"wf16": np.zeros((3, 4), np.float32)},
        views | {"wf16": np.full((3, 2), np.nan, np.float32)},
        views | {"other": views["small"]},
    ]:
        with pytest.raises(ValueError):
            pca.join(bad, "gated", 2)
    with pytest.raises(ValueError):
        pca.join(views, "wide", 2)


def test_blocked_transform_refuses_invalid_data():
    x, train = examples()
    fitted = sv.fit_projection(x, train, 6)
    for rows, power, group in [(x[:0], 0, 3), (x, 0.5, 3), (x, 0, 0), (x[:, :-1], 0, 3)]:
        with pytest.raises(ValueError):
            pca.reduce(fitted, rows, power, group)
