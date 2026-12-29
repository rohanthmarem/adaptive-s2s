import numpy as np
import pytest
import torch

from scripts import v6_long_speech_readout as job


@pytest.fixture
def shared():
    return {
        k: np.full((3, v), i + 1, dtype=np.float32) for i, (k, v) in enumerate(job.WIDTHS.items())
    }


@pytest.mark.parametrize(
    "arm,names",
    [
        ("small", ("small",) * 5),
        ("wide", ("small", "wide_delta", "early", "middle", "final")),
        ("raw", ("small", "wide_delta", "raw4", "raw8", "raw16")),
        ("gated", ("small", "wide_delta", "wf4", "wf8", "wf16")),
        ("project", ("small", "small", "wf4", "wf8", "wf16")),
        ("pair", ("small", "wide_delta", "wf8", "wf16", "pair24")),
    ],
)
def test_no_alias_mixing(arm, names, shared, monkeypatch):
    assert job.layout(arm) == names
    trans = {k: object() for k in names}
    hits = []

    def project(basis, rows, power):
        source = next(k for k, v in trans.items() if v is basis)
        assert rows is shared[source]
        assert power == 0.25
        hits.append(source)
        return rows[:, :2]

    monkeypatch.setattr(job.sv, "project", project)
    values = job.vectors(shared, names, trans, 0.25)
    assert hits == list(dict.fromkeys(names))
    np.testing.assert_array_equal(values, np.concatenate([shared[k][:, :2] for k in names], axis=1))


@pytest.mark.parametrize(
    "bad", ["missing", "wrong", "extra", "nan", "dtype", "power", "width", "n"]
)
def test_wrong_projection(bad, shared, monkeypatch):
    names = job.layout("gated")
    model = dict.fromkeys(names, object())
    if bad == "missing":
        del model["small"]
    if bad == "wrong":
        del shared["wf4"]
    if bad == "extra":
        model["future"] = object()
    if bad == "nan":
        shared["wf4"][2, 0] = np.nan
    if bad == "dtype":
        shared["wf4"] = shared["wf4"].astype(np.float64)
    if bad == "width":
        shared["wf8"] = shared["wf8"][:, :-1]
    if bad == "n":
        shared["small"] = shared["small"][:2]
    monkeypatch.setattr(job.sv, "project", lambda b, rows, power: rows[:, :2])
    with pytest.raises(ValueError):
        job.vectors(shared, names, model, 0.75 if bad == "power" else 0.25)


def test_reset_and_temperature_apply_before_mean():
    calls = []

    class Head:
        def __init__(self, idx):
            self.idx = idx

        def __call__(self, features, history):
            assert torch.count_nonzero(history) == 0
            assert features.shape == (1, 10)
            calls.append(self.idx)
            return features[:, :8] + self.idx, None

    x = np.arange(30, dtype=np.float32).reshape(3, 10)
    scales = [0.25, 1.5, 3]
    out = job.logits(x, [(Head(i), temp) for i, temp in enumerate(scales)])
    assert out.shape == (3, 3, 8) and out.dtype == np.float32
    assert len(calls) == 9
    for i, k in enumerate(scales):
        np.testing.assert_array_equal(out[:, i], (x[:, :8] + i) * k)


@pytest.mark.parametrize(
    "bad", ["temp", "tiny", "nan", "inf", "shape", "heads", "n", "dimension", "input_nan"]
)
def test_head_contract(bad):
    x = np.ones((3, 10), np.float32)
    if bad == "input_nan":
        x[-1, -1] = np.nan
    if bad == "n":
        x = x[:0]
    if bad == "dimension":
        x = x.reshape(-1)

    def model(y, z):
        scores = torch.ones((1, 8))
        if bad == "shape":
            scores = scores[:, :7]
        if bad in ("nan", "inf"):
            scores[0, 0] = float(bad)
        return scores, None

    heads = [(model, {"tiny": 0, "temp": 3.1}.get(bad, 2))] * (2 if bad == "heads" else 3)
    with pytest.raises(ValueError):
        job.logits(x, heads)


def test_class_removal_and_vote_order():
    scores = np.zeros((1, 3, 8), np.float32)
    source = list(job.CLASSES)
    source.reverse()
    source.insert(5, "calm")
    scores[:, :, 5] = 100
    scores[:, :2, 0] = 1
    scores[:, 2, -1] = 10
    choice, votes = job.choose(scores, source)
    assert choice.tolist() == [0]
    assert votes.tolist() == [[6, 6, 0]]


@pytest.mark.parametrize(
    "bad", ["count", "dtype", "keys", "extra", "head", "calm", "duplicate", "length", "nan", "inf"]
)
def test_bad_labels_or_scores(bad):
    labels = [*job.CLASSES, "calm"]
    scores = np.ones((4, 3, 8), np.float32)
    if bad == "count":
        scores = scores[:0]
    if bad == "dtype":
        scores = scores.astype(np.float64)
    if bad == "head":
        scores = scores[:, :2]
    if bad == "extra":
        labels.append("unknown")
    if bad == "keys":
        labels[2] = "other"
    if bad == "calm":
        labels[-1] = "bored"
    if bad == "duplicate":
        labels[-2] = labels[0]
    if bad == "length":
        scores = scores[:, :, :7]
    if bad in ("nan", "inf"):
        scores[-1, -1, -1] = float(bad)
    with pytest.raises(ValueError):
        job.choose(scores, labels)


def test_order_and_file_marker(tmp_path):
    values = {k: np.ones((280, 3, 8), np.float32) for k in job.ARMS}
    values["prior"] = np.full((280, 7), 1 / 7, np.float64)
    path = tmp_path / "logits.npz"
    marker = {"order": "a", "head": "b"}
    job.persist(path, marker, values)
    replay = job.restore(path, marker)
    assert all(np.array_equal(value, replay[k]) for k, value in values.items())
    with pytest.raises(ValueError):
        job.persist(path, marker, values)
    for k in marker:
        with pytest.raises(ValueError):
            job.restore(path, marker | {k: "x"})
    path.write_bytes(path.read_bytes() + b"!")
    with pytest.raises(ValueError):
        job.restore(path, marker)


@pytest.mark.parametrize(
    "bad",
    [
        "extra",
        "missing",
        "dtype",
        "shape",
        "nan",
        "n",
        "prior",
        "prior_n",
        "prior_neg",
        "prior_sum",
    ],
)
def test_exact_ledger_before_opening_truth(bad):
    values = {k: np.ones((280, 3, 8), np.float32) for k in job.ARMS}
    values["prior"] = np.full((280, 7), 1 / 7, np.float64)
    if bad == "extra":
        values["light"] = values["gated"]
    if bad == "missing":
        del values["pair"]
    if bad == "shape":
        values["raw"] = values["raw"][:, :, :6]
    if bad == "n":
        values["wide"] = values["wide"][:-1]
    if bad == "dtype":
        values["project"] = values["project"].astype(np.float64)
    if bad == "nan":
        values["small"][-1, -1, -1] = np.nan
    if bad == "prior":
        values["prior"] = values["prior"][:, 0]
    if bad == "prior_n":
        values["prior"] = values["prior"][:-1]
    if bad == "prior_neg":
        values["prior"][0, 0] = -1.3
    if bad == "prior_sum":
        values["prior"][1, 4] = 1
    with pytest.raises(ValueError):
        job.validate(values)
