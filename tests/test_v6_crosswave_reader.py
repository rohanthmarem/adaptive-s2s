from types import SimpleNamespace

import numpy as np
import pytest

from scripts import v6_crosswave_bank as bank
from scripts import v6_crosswave_reader as reader


@pytest.mark.parametrize(
    "arm,selected",
    [
        ("cross", ("x8", "x15", "x18")),
        ("depth15", ("x8", "x12", "x15")),
        ("depth18", ("x8", "x12", "x18")),
        ("xraw", ("xr8", "xr15", "xr18")),
    ],
)
def test_same_budget_and_exact_views(arm, selected):
    panel = {k: np.full((7, 192), i, np.float32) for i, k in enumerate(bank.NAMES)}
    result = reader.join(panel, arm)
    assert result.shape == (7, 960)
    for part, key in zip(
        np.split(result, 5, axis=1), bank.SHARED + selected, strict=True
    ):
        np.testing.assert_array_equal(part, panel[key])


@pytest.mark.parametrize(
    "fail", ["missing", "dtype", "width", "rows", "nan", "extra", "renamed"]
)
def test_bad_design(fail):
    panel = {k: np.zeros((4, 192), np.float32) for k in bank.NAMES}
    if fail == "missing":
        panel.pop("x12")
    if fail == "dtype":
        panel["x8"] = panel["x8"].astype(np.float64)
    if fail == "width":
        panel["x18"] = panel["x18"][:, :191]
    if fail == "rows":
        panel["xr15"] = panel["xr15"][:-1]
    if fail == "nan":
        panel["wide_delta"][2, 5] = np.nan
    if fail == "extra":
        panel["extra"] = panel["x8"]
    with pytest.raises(ValueError):
        reader.join(panel, "early" if fail == "renamed" else "cross")


def test_permutation_respects_actors_moves_three_views_together_and_preserves_singletons():
    actors = np.array(["2", "3", "2", "4", "3", "2"])
    donor, n = reader.permutation(actors)
    assert donor.tolist() == [5, 4, 0, 3, 1, 2]
    assert n == 1
    assert (actors[donor] == actors).all()
    current = np.arange(len(actors) * 960, dtype=np.float32).reshape(len(actors), 960)
    shifted = reader.shifted(current, donor)
    assert np.array_equal(shifted[:, :384], current[:, :384])
    assert np.array_equal(shifted[:, 384:], current[donor, 384:])
    assert not np.shares_memory(shifted, current)


@pytest.mark.parametrize(
    "actors",
    [
        np.array([]),
        np.zeros((2, 2)),
        np.array(["a", ""]),
        np.array([None]),
        np.array([np.nan]),
    ],
)
def test_missing_actor(actors):
    with pytest.raises(ValueError):
        reader.permutation(actors)


def test_shuffle_history_is_unchanged():
    import torch

    x = np.array([np.full(960, j, dtype=np.float32) for j in (1, 2, 3)])
    donors = np.array([2, 0, 1])
    history = np.array([[[-1], [0], [1]], [[2], [-1], [1]]])

    def reference(orig, indices):
        assert np.array_equal(orig, x)
        return np.where(indices < 0, 0, orig[indices[:, 0]])

    def model(now, past):
        assert torch.equal(now[:, :384], torch.from_numpy(x[:, :384]))
        return (now[:, 384:392] + 10 * past[:, :8],)

    got = reader.shuffled_logits(model, x, history, donors, 0.5, reference)
    assert got.shape == (2, 3, 8)
    np.testing.assert_array_equal(got[:, :, 0], [[1.5, 5.5, 11], [16.5, 0.5, 11]])


def test_training_projects_once_and_retains_preexisting_basis(tmp_path, monkeypatch):
    monkeypatch.setattr(bank, "ROOT", tmp_path / "current")
    before = {k: "old." + k for k in bank.SHARED}
    calls = []

    def basis(path, raw, mask, metadata, build, rank):
        key = metadata["view"]
        shared = key in bank.SHARED
        assert metadata["branch"] == ("original" if shared else "current")
        assert build != shared
        assert rank == 192
        assert mask.tolist() == [True, False]
        calls.append(key)
        return key, before[key] if shared else key

    cfg = {"rank": 192, "exponents": [0, 0.25]}
    pca = SimpleNamespace(basis=basis, reduce=lambda proj, x, power: (proj, power))
    base = SimpleNamespace(
        pca=pca, CFG=cfg, pool=SimpleNamespace(ROOT=tmp_path / "old")
    )
    stamp = {"branch": "current", "earlier": {"branch": "original"}}

    def rows():
        for k in bank.NAMES:
            yield k, np.zeros((2, 400), dtype=np.float32)

    basis_map, record, mapped = reader.project_training(
        base, rows(), np.array([True, False]), stamp, before, True
    )
    assert calls == list(bank.NAMES)
    assert basis_map == dict(zip(bank.NAMES, bank.NAMES, strict=True))
    assert all(record[k] == v for k, v in before.items())
    assert mapped == reader.transform(base, rows(), basis_map)
    assert mapped[1]["x18"] == ("x18", 0.25)
    with pytest.raises(ValueError):
        reader.project_training(
            base,
            rows(),
            np.array([True, False]),
            stamp,
            dict.fromkeys(bank.SHARED, "changed"),
            True,
        )
    with pytest.raises(ValueError):
        reader.transform(base, iter(list(rows())[:-1]), basis_map)
    with pytest.raises(ValueError):
        reader.transform(base, iter(reversed(list(rows()))), basis_map)
