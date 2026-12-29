import numpy as np
import pytest
import torch

from scripts import v6_language_fit as original
from scripts import v6_persian_fit as study
from scripts.v6_cache import save


def sample():
    features = np.random.default_rng(10).normal(size=(72, 12)).astype(np.float32)
    return features, np.arange(72) % 6, (np.arange(42), np.arange(42, 54), np.arange(54, 72))


def test_reproducible_three_real_classifier_starts_cannot_see_held_answers(monkeypatch):
    monkeypatch.setitem(original.RECIPE, "epochs", 3)
    x, labels, fold = sample()
    first = study.fit_all(x, labels, fold)
    labels[fold[2]] = -20
    again = study.fit_all(x, labels, fold)
    assert first["prob"].shape == (3, 18, 6)
    assert first["prob"].dtype == np.float32
    np.testing.assert_allclose(first["prob"].sum(-1), 1, atol=2e-6)
    assert not np.array_equal(first["prob"][0], first["prob"][1])
    assert first["selection"].shape == (3, 2)
    assert (first["selection"][:, 0] >= 1).all() and (first["selection"][:, 0] <= 3).all()
    for name in first:
        np.testing.assert_array_equal(first[name], again[name])
    torch.manual_seed(42)
    reader = original.FrameSet(torch.from_numpy(x), torch.ones(len(x), dtype=torch.int64))
    epoch, correct, p = original.train(
        reader, torch.as_tensor(labels), fold, 6, torch.Generator().manual_seed(42)
    )
    assert first["selection"][0].tolist() == [epoch, correct]
    np.testing.assert_array_equal(p.numpy(), first["prob"][0])


@pytest.mark.parametrize(
    "problem", ["invalid", "order", "dup", "leak", "missing", "dtype", "badlabel", "nan"]
)
def test_fit_refuses_corrupt_partitions_before_training(monkeypatch, problem):
    x, y, (a, b, c) = sample()
    if problem == "invalid":
        c[-1] = len(y)
    if problem == "order":
        x = x[:-1]
    if problem == "dup":
        c[-1] = c[0]
    if problem == "leak":
        b[0] = a[-1]
    if problem == "missing":
        a = a[1:]
    if problem == "dtype":
        x = x.astype(np.float64)
    if problem == "badlabel":
        y[0] = 6
    if problem == "nan":
        x[-1, 0] = np.nan
    monkeypatch.setattr(original, "train", lambda *args: pytest.fail("started fitting"))
    with pytest.raises(ValueError):
        study.fit_all(x, y, (a, b, c))


def sample_payload():
    return {
        "test": np.arange(54, 72),
        "selection": np.array([[4, 8], [7, 8], [9, 9]]),
        "prob": np.full((3, 18, 6), 1 / 6, dtype=np.float32),
    }


def test_checkpoint_requires_exact_source_and_returns_same_prediction_bytes(tmp_path):
    file = tmp_path / "a.npz"
    meta = {"arm": "a"}
    fold = sample()[-1]
    x, sha = study.record(file, meta, fold, sample_payload)
    y, key = study.record(file, meta, fold, lambda: pytest.fail("rescored"))
    for k in x:
        np.testing.assert_array_equal(x[k], y[k])
    assert key == sha
    with pytest.raises(ValueError):
        study.record(file, {"arm": "b"}, fold)
    file.with_suffix(".json").unlink()
    with pytest.raises(ValueError):
        study.record(file, meta, fold, lambda: pytest.fail("overwritten"))


@pytest.mark.parametrize(
    "error",
    [
        "permute",
        "not_unit",
        "range",
        "zero_epoch",
        "late",
        "missing",
        "extra",
        "count",
        "dtype",
        "repeat",
        "bad_dim",
    ],
)
def test_valid_receipt_is_insufficient_for_invalid_probabilities_or_split(tmp_path, error):
    file = tmp_path / "a.npz"
    x = sample_payload()
    if error == "permute":
        x["test"] = x["test"][::-1]
    if error == "not_unit":
        x["prob"] *= 0.8
    if error == "range":
        x["prob"][1, 0, :2] = [-0.01, 1 / 3 + 0.01]
    if error == "zero_epoch":
        x["selection"][0, 0] = 0
    if error == "late":
        x["selection"][0, 0] = 101
    if error == "missing":
        del x["test"]
    if error == "extra":
        x["unused"] = np.array(1)
    if error == "count":
        x["selection"][0, 1] = 13
    if error == "dtype":
        x["selection"] = x["selection"].astype(float)
    if error == "repeat":
        x["prob"] = x["prob"][:2]
    if error == "bad_dim":
        x["prob"] = x["prob"].reshape(3, 6, 18)
    save(file, {}, x)
    with pytest.raises(ValueError):
        study.record(file, {}, sample()[-1])
