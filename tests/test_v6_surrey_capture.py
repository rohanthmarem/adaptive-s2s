import numpy as np
import pytest
import torch

from scripts import v6_surrey as data
from scripts import v6_surrey_capture as study


def fake(arm, lengths, dim):
    return {
        "states": np.zeros((sum(lengths), dim), np.float16),
        "lengths": np.array(lengths),
        "parity": np.array(0.0),
    }


def test_bank_preserves_exact_native_frame_counts():
    for arm, width, counts in [
        ("causal42", 42, [4, 8]),
        ("guided_medium232", 320, [1, 2]),
        ("continued", 384, [1, 2]),
        ("wide_delta", 640, [1, 2]),
        ("emotion2vec_base", 768, [3, 7]),
    ]:
        src = fake(arm, counts, width)
        record = study.audit(arm, src, [1280, 2560])
        assert record == {"rows": 2, "frames": sum(counts), "width": width, "parity": 0.0}
        with pytest.raises(ValueError):
            study.audit(arm, src, [2560, 1280])


@pytest.mark.parametrize(
    "kind",
    [
        "nan",
        "partial",
        "shape",
        "permuted",
        "wrong_type",
        "parity",
        "inf_parity",
        "negative_parity",
        "extra",
    ],
)
def test_reject_incomplete_features(kind):
    item = fake("wide", [1, 2], 768)
    if kind == "partial":
        item["states"] = item["states"][:-1]
    elif kind == "nan":
        item["states"][1, 2] = np.nan
    elif kind == "shape":
        item["states"] = item["states"][:, :767]
    elif kind == "permuted":
        item["lengths"] = item["lengths"][::-1]
    elif kind == "wrong_type":
        item["lengths"] = item["lengths"].astype(float)
    elif kind == "extra":
        item["label"] = np.zeros(2)
    else:
        item["parity"] = np.array(
            {"parity": 0.00016, "inf_parity": float("inf"), "negative_parity": -1.0}[kind]
        )
    with pytest.raises(ValueError):
        study.audit("wide", item, [1280, 2560])


def test_wave_verified_at_utterance_boundary():
    values = [np.linspace(-1, 1, n, dtype=np.float32) for n in (1280, 2560, 3467)]
    receipt = study.wave_receipt(values, 3)
    assert receipt["samples"] == [1280, 2560, 3467]
    assert receipt != study.wave_receipt(values[::-1], 3)
    for bad in [
        values[:-1],
        [*values[:2], values[0]],
        [*values[:2], np.ones(100, np.float32)],
        [*values[:2], np.full(1500, np.nan, np.float32)],
    ]:
        with pytest.raises(ValueError):
            study.wave_receipt(bad, 3)


def test_predictions_follow_the_frozen_folds_and_only_use_valid_for_selection(monkeypatch):
    ids = data.expected()
    tracker = []

    class Holder:
        segments = range(480)

    monkeypatch.setattr(study.fit, "load_frames", lambda path: Holder())

    def probe(x, y, indices, classes, generator):
        assert isinstance(x, Holder) and len(y) == 480 and classes == 7
        train, valid, test = indices
        assert len(train) == 192 and len(valid) == 96 and len(test) == 120
        assert not set(y[train].tolist()) - set(range(7))
        tracker.append((train.tolist(), valid.tolist(), test.tolist()))
        return 17, 75, torch.eye(7)[y[test]]

    monkeypatch.setattr(study.fit, "train", probe)
    output = study.predict(None, ids, "unseen", 1)
    cuts = list(data.cuts(ids, "unseen", 1))
    study.check_predictions(output, cuts)
    assert output["fit"].tolist() == [[17, 75, 96, 120]] * 4
    assert tracker == [tuple(x.tolist() for x in group) for group in cuts]
    assert np.array_equal(output["probs"].argmax(1), [ids[i].label for i in output["held"]])
    for k, value in [
        ("held", np.roll(output["held"], 1)),
        ("fit", output["fit"] + 1),
        ("probs", output["probs"] + 0.01),
        ("probs", output["probs"].astype(int)),
        ("bad", np.ones(3)),
    ]:
        with pytest.raises(ValueError):
            study.check_predictions({**output, k: value}, cuts)


def test_refuse_silent_replacement_after_source_change(tmp_path):
    p = tmp_path / "test.npz"
    factory = lambda: {"x": np.ones(3)}
    study.store_once(p, {"corpus": "s"}, factory)
    assert study.store_once(p, {"corpus": "s"}, lambda: pytest.fail("recomputed")) is False
    with pytest.raises(ValueError):
        study.store_once(p, {"corpus": "different"}, factory)
    p.write_bytes(b"incomplete")
    with pytest.raises(ValueError):
        study.store_once(p, {"corpus": "s"}, factory)


def test_build_rejects_audio_from_different_order(monkeypatch):
    raw = [np.ones(1280, dtype=np.float32), np.zeros(1280, dtype=np.float32)]
    monkeypatch.setattr(study, "N", 2)
    monkeypatch.setattr(study.data, "checked", lambda: None)
    monkeypatch.setattr(study.bank.seal, "sealed", lambda: None)
    monkeypatch.setattr(study, "inputs", lambda arm: {})
    monkeypatch.setattr(study, "raw_info", lambda: study.wave_receipt(raw, 2))
    monkeypatch.setattr(study, "speech", lambda: raw[::-1])
    monkeypatch.setattr(
        study, "evaluate", lambda *a: pytest.fail("Used teacher before audio check")
    )
    with pytest.raises(ValueError, match="Teacher input"):
        study.extract("emotion2vec_base")


def test_split_fingerprint_tracks_pool_and_index_order():
    ids = data.expected()
    a = list(data.cuts(ids, "unseen", 1))
    b = list(data.cuts(ids, "matched", 1))
    assert study.split_id(a) != study.split_id(b)
    assert study.split_id(a) != study.split_id(a[::-1])
    assert study.split_id(a) == study.split_id(data.cuts(ids, "unseen", 1))
    assert study.split_id(a) != study.split_id([(f, d, t[::-1]) for f, d, t in a])


def test_probe_replays_exactly_from_one_fit_seed(tmp_path):
    ids = data.expected()
    f = tmp_path / "x.npz"
    np.savez(
        f,
        states=np.random.default_rng(81).normal(size=(480, 2)).astype(np.float16),
        lengths=np.ones(480, dtype=np.int64),
    )
    first = study.predict(f, ids, "unseen", 0)
    torch.rand(63)
    again = study.predict(f, ids, "unseen", 0)
    for key in first:
        np.testing.assert_array_equal(first[key], again[key])
