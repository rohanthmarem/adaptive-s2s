import numpy as np
import pytest

from scripts.v6_libri_score import affine, metrics, moment, rotate, uncertainty


def test_difference_of_sufficient_statistics_matches_a_train_only_fit():
    rng = np.random.default_rng(41)
    x = rng.normal(size=(36, 5))
    x[:16, 0] = 0.
    y = np.round(x[:, 2] + 2.3 * x[:, 4])
    keep = np.arange(len(y)) < 16
    matrix = moment(x, y) - moment(x[~keep], y[~keep])
    coef, bias = affine(matrix, .1)
    z = (x - x[keep].mean(0)) / np.maximum(x[keep].std(0), 1e-6)
    z[:, 0] = 0.
    beta = np.linalg.solve(z[keep].T @ z[keep] + 1.6 * np.eye(5), z[keep].T @ y[keep])
    np.testing.assert_allclose(x @ coef + bias, z @ beta + y[keep].mean(), atol=1e-8)


def test_rotation_keeps_word_order_and_utterances_separate():
    np.testing.assert_equal(rotate(np.arange(6), [1, 3, 2]), [0, 3, 1, 2, 5, 4])
    with pytest.raises(ValueError):
        rotate(np.arange(6), [1, 2])


def test_listener_metric_keeps_silent_votes_and_late_uncovered_words():
    x = np.array([0., .7, .3, 0., 0., .3])
    scores = np.array([0., .78, .4, .5, 0., .2])
    report = metrics(x, scores, [3, 2, 1], [5, 1, 3])
    assert report["turns"] == 3 and report["words"] == 6
    assert report["has_vote"] == 2 and report["top1_hit"] == 1.
    assert report["top1_mass"] == pytest.approx(1 / 3)
    assert report["within_pearson"] > 0
    assert report["four_plus_pearson"] > .99
    with pytest.raises(ValueError):
        metrics(x, scores[:-1], [3, 2, 1], [5, 1, 3])


def test_resampling_preserves_reader_pairs_and_rejects_mismatch():
    old = {r: {"pearson": p} for r, p in zip("abc", [.1, .2, .3], strict=True)}
    new = {k: {"pearson": v["pearson"] + .2} for k, v in old.items()}
    summary = uncertainty(old, new)
    assert summary["delta"] == pytest.approx(.2)
    assert summary["delta95"] == pytest.approx([.2, .2])
    with pytest.raises(ValueError):
        uncertainty(old, {"b": new["b"]})


def test_predicted_words_are_invariant_to_held_reader_labels():
    from scripts.v6_libri_score import crossfit

    rng = np.random.default_rng(16)
    data = {}
    for reader in "abc":
        x = rng.random((20, 14))
        y = x[:, 12] + x[:, 0] / 4
        data[reader] = (x, y, np.arange(20) < 16, [5, 5, 5, 5])

    def predict():
        return crossfit(list(data), data.get, width=11)

    original = predict()
    x, y, train, lengths = data["c"]
    data["c"] = (x, 1 - y, train, lengths)
    changed = predict()
    assert not np.allclose(original["a"]["held"], changed["a"]["held"])
    np.testing.assert_allclose(original["c"]["held"], changed["c"]["held"], atol=1e-12)
    np.testing.assert_allclose(original["c"]["swap"], changed["c"]["swap"], atol=1e-12)
    data["c"] = (x, np.where(train, y, 1 - y), train, lengths)
    masked = predict()
    for key in data:
        np.testing.assert_allclose(original[key]["authors"], masked[key]["authors"], atol=1e-12)


def test_listener_alert_precision_counts_readings_without_an_alert(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    from scripts.v6_libri_bench import alerts

    labels = np.array([0., .8, .4, .4, .2, .2])
    peaks = np.array([5, 255, 0, 255, 255, 255], dtype=np.uint8)
    config = {"gap": {"cut": 206}, "max": {"cut": 246}}
    res = alerts(labels, peaks, [2, 2, 2], config)
    assert res["gap"] == {"calls": 1, "rate": 1 / 3, "among_strongest": 1., "mean_vote": .8,
                          "no_vote": 0, "majority": 1, "agreement": 1 / 3}
    assert res["max"] == res["gap"]
    zero = alerts(labels, np.zeros_like(peaks), [2, 2, 2], config)["gap"]
    assert zero["calls"] == 0 and zero["mean_vote"] is None


def test_frozen_profile_reads_stored_unsigned_bytes_without_overflow(tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from scripts import v6_libri_bench as bench

    monkeypatch.setattr(bench, "FEATURES", tmp_path)
    folder = tmp_path / "alpha157"
    folder.mkdir()
    np.savez(folder / "example.npz", focus=np.array([0, 2, 255, 45], dtype=np.uint8))
    monkeypatch.setattr(bench, "HEAD", tmp_path / "head.npz")
    bench.HEAD.write_bytes(b"temporary")
    bench.HEAD.with_name("gate.json").write_text('{"projection": "' + bench.digest(bench.HEAD) + '"}')
    import json

    config = json.loads((bench.ROOT / bench.CFG["frozen_gate_report"]).read_bytes())
    config["profile"] = bench.digest(bench.HEAD.with_name("gate.json"))
    fixture = tmp_path / "rules.json"
    fixture.write_text(json.dumps(config))
    monkeypatch.setitem(bench.CFG, "frozen_gate_report", str(fixture))
    info = {"target": [0., 0., .8, 0.], "words": ["a", "b", "c", "d"], "listeners": 3, "split": "test"}
    grouped = {"example": bench.metadata({"a": info}, ["a"])}
    predictions, study = bench.frozen(grouped)
    assert study["zero_codes"] == 1 and study["decisions"]["gap"]["calls"] == 1
    assert predictions["example"]["swap"][3] == 1
    assert bench.summarize(grouped, grouped, predictions)["authors"]["top1_mass"] == .8
