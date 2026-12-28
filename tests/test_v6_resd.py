import io

import numpy as np
import pytest
import soundfile as sf

from scripts import v6_resd as data


def wav(n=4410, sr=44100, channels=2):
    buffer = io.BytesIO()
    t = np.arange(n)[:, None] / sr
    sf.write(buffer, np.sin(2 * np.pi * t * np.arange(1, channels + 1) * 250), sr, format="WAV")
    return buffer.getvalue()


def test_decode_matches_channel_mean_before_resampling():
    import soxr

    clip = wav()
    waveform, rate = data.decode(clip)
    original, _ = sf.read(io.BytesIO(clip), dtype="float32")
    np.testing.assert_array_equal(waveform, soxr.resample(original.mean(1), 44100, 16000))
    assert rate == 44100
    assert waveform.shape == (1600,)
    assert waveform.dtype == np.float32


@pytest.mark.parametrize("bad", [None, b"empty", wav(n=400), wav(sr=8000), wav(channels=3)])
def test_invalid_media(bad):
    with pytest.raises(TypeError if bad is None else ValueError):
        data.decode(bad)


def test_quarantine_and_exact_audio_column(monkeypatch, tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    monkeypatch.setattr(data, "ROOT", tmp_path)
    clip = wav(sr=16000, channels=1)
    observed = []
    table = pa.table(
        {
            "speech": [{"bytes": clip, "path": "secret"}] * 3,
            "emotion": ["secret"] * 3,
            "name": ["secret"] * 3,
        }
    )
    for key in ("train", "test"):
        p = tmp_path / (key + ".parquet")
        pq.write_table(table, p, row_group_size=2)
        monkeypatch.setitem(
            data.SPEC["split"],
            key,
            {"rows": 3, "bytes": p.stat().st_size, "sha": data.digest(p), "path": p.name},
        )
    method = pq.ParquetFile.iter_batches

    def watched(self, *a, **kw):
        observed.append(kw["columns"])
        return method(self, *a, **kw)

    monkeypatch.setattr(pq.ParquetFile, "iter_batches", watched)
    assert list(data.column("test", "speech")) == [clip] * 3
    assert list(data.column("train", "emotion")) == ["secret"] * 3
    for forbidden in ("name", "emotion", "path", "speech.path"):
        with pytest.raises(ValueError):
            list(data.column("test", forbidden))
    assert observed == [["speech.bytes"], ["emotion"]]
    p.write_bytes(p.read_bytes() + b"!")
    with pytest.raises(ValueError):
        list(data.column("test", "speech"))


def test_atomic_locks_immutable(tmp_path):
    target = tmp_path / "stamp.json"
    data.lock(target, {"n": 1})
    data.lock(target, {"n": 1})
    with pytest.raises(ValueError):
        data.lock(target, {"n": 3})
    assert data.digest(target) != ""


def test_exact_overlap_counts_keep_first():
    a, b, c, d, e = [data.identity(np.float32([x])) for x in range(5)]
    train = [a, b, b]
    test = [b, c, d, d, a, e]
    report, mask = data.overlap(train, test)
    assert report == {"train_duplicates": 1, "test_duplicates": 1, "test_in_train": 2, "kept": 3}
    assert mask.tolist() == [False, True, True, False, False, True]


def test_expected_shapes_and_empty_waves():
    counts = np.array([5300, 4049])
    assert data.lengths("duration_rms", counts).tolist() == [1, 1]
    assert data.lengths("causal42", counts).tolist() == [16, 12]
    assert data.lengths("emotion2vec_base", counts).tolist() == [16, 12]
    assert data.lengths("wide", counts).tolist() == [4, 3]
    with pytest.raises(ValueError):
        data.lengths("other", counts)


def test_audio_order_bound_to_digest(tmp_path):
    waves = [np.float32([2, 3]), np.float32([1, 4, 5])]
    ids = list(map(data.identity, waves))
    row = {"sizes": [2, 3], "ids": ids}
    saved = {"pcm": np.concatenate(waves)}
    assert len(data.waves(saved, row)) == 2
    for bad in (
        np.array([3, 2, 1, 4, 5], np.float32),
        saved["pcm"][:-1],
        saved["pcm"].astype(float),
    ):
        with pytest.raises(ValueError):
            data.waves({"pcm": bad}, row)


def test_selection_and_controls_ignore_validation_and_test():
    from scripts import v6_resd_probe as fit

    labels = np.arange(1116) % 7
    ids = fit.split(20261226, labels)
    wanted = np.random.default_rng(20261226).permutation(1116)
    train, valid, held = ids
    np.testing.assert_array_equal(train, wanted[112:])
    np.testing.assert_array_equal(valid, wanted[:112])
    np.testing.assert_array_equal(held, np.arange(1116, 1396))
    labels = np.array([0, 0, 0, 1, 1, 1, 1])
    rates = np.array([16, 16, 16, 44, 44, 44, 44, 99, 44, 16])
    ref = fit.modes(labels, rates, np.arange(5))
    assert ref["train_mode"].tolist() == [0, 0, 0]
    assert ref["rate_mode"].tolist() == [0, 1, 0]
    with pytest.raises(ValueError):
        fit.modes(labels, rates, np.array([3, 4, 9]))
    with pytest.raises(ValueError):
        fit.split(20261226, np.zeros(1116))


def test_sanity_all_classes_if_rate_subset_misses_class():
    from scripts import v6_resd_score as score

    y = np.array([2, 2, 1, 1], dtype=np.int64)
    pred = np.array([[2, 0, 1, 1], [2, 0, 1, 0]])
    trial = score.metrics(y, pred, 3)
    assert trial["WA"] == pytest.approx(0.625)
    assert trial["UA"] == pytest.approx(0.625)
    assert trial["WF1"] == pytest.approx(0.75)
    assert trial["per_class"] == [None, 0.75, 0.5]
    assert trial["range_WA"] == [0.5, 0.75]
    with pytest.raises(ValueError):
        score.metrics(y, pred + 3, 3)


def test_scores_match_prior_for_complete_partition():
    from scripts import v6_language_score as legacy
    from scripts import v6_resd_score as score

    y = np.arange(84) % 7
    pred = np.random.default_rng(19).integers(7, size=(5, 84))
    stats = score.metrics(y, pred, 7)
    for name in ("WA", "UA", "WF1"):
        ref = [legacy.stats(y, x, y)[name] for x in pred]
        assert stats[name] == pytest.approx(np.mean(ref))


def test_ci_resamples_pcm_groups_not_fits_or_clips():
    from scripts import v6_resd_score as score

    ids = ["a"] * 15 + ["b"] * 2
    a = np.array([0.5] * 15 + [0, 0])
    b = np.array([0] * 15 + [1, 1])
    result = score.paired(a, b, ids)
    assert result["units"] == 2
    assert result["delta"] == pytest.approx(np.mean(a - b))
    assert result["ci"] == [-1.0, 0.5]
    assert result["wins"] == 15
    assert result["losses"] == 2
    assert score.paired(b, b, ids)["ci"] == [0.0, 0.0]


def test_corrupted_prediction_is_rejected():
    from scripts import v6_resd_probe as fit

    labels = np.arange(1116) % 7
    seed = data.SPEC["validation"]["seeds"][1]
    train, valid, test = fit.split(seed, labels)
    item = {
        "train": train,
        "valid": valid,
        "test": test,
        "probs": np.full((280, 7), 1 / 7, dtype=np.float32),
        "fit": np.array([91, 70]),
    }
    fit.validate(item, labels, seed)
    for key, bad in [
        ("train", train[::-1]),
        ("valid", valid[1:]),
        ("test", test[::-1]),
        ("fit", np.array([0, 10])),
        ("fit", np.array([100, 113])),
        ("probs", item["probs"] * 2),
        ("probs", np.zeros((280, 6))),
        ("probs", np.full((280, 7), np.nan)),
    ]:
        with pytest.raises(ValueError):
            fit.validate(item | {key: bad}, labels, seed)


def test_miniature_replay_with_withheld_targets(tmp_path, monkeypatch):
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq

    from scripts import v6_language_fit as fit
    from scripts import v6_resd_probe as probe
    from scripts import v6_resd_score as score

    monkeypatch.setattr(data, "ROOT", tmp_path)
    monkeypatch.setattr(data, "INPUTS", tmp_path / "inputs.json")
    monkeypatch.setattr(data, "SEALED", tmp_path / "predictions.json")
    monkeypatch.setattr(data, "INDEX", tmp_path / "index.json")
    monkeypatch.setattr(score, "OUTPUT", tmp_path / "score.json")
    monkeypatch.setattr(data, "protocol", lambda: {"source": "mock", "plan": "mock"})
    monkeypatch.setattr(data, "committed", lambda p: json.loads(p.read_bytes()))
    monkeypatch.setattr(probe, "N", 49)
    monkeypatch.setattr(probe, "HELD", 14)
    monkeypatch.setattr(probe, "DEV", 7)
    monkeypatch.setattr(probe, "SEEDS", probe.SEEDS[:1])
    monkeypatch.setattr(probe, "ARMS", ["duration_rms", "causal42"])
    monkeypatch.setitem(score.SPEC, "primary_contrast", probe.ARMS)
    monkeypatch.setitem(score.SPEC, "secondary", ["rate_mode", "train_mode"])
    monkeypatch.setitem(fit.RECIPE, "epochs", 2)
    monkeypatch.setitem(data.SPEC, "fit", fit.RECIPE)
    for offset, (key, n) in enumerate((("train", 49), ("test", 14))):
        clips = [wav(n=1600 + i + offset * 180, channels=1, sr=16000) for i in range(n)]
        p = tmp_path / (key + ".parquet")
        pq.write_table(
            pa.table(
                {"speech": [{"bytes": x} for x in clips], "emotion": [str(i % 7) for i in range(n)]}
            ),
            p,
        )
        monkeypatch.setitem(
            data.SPEC["split"],
            key,
            {"rows": n, "bytes": p.stat().st_size, "sha": data.digest(p), "path": p.name},
        )
    data.prepare()
    with pytest.raises(FileNotFoundError):
        score.score()
    for arm in probe.ARMS:
        data.extract(arm, 60)
        probe.run(arm, 60)
    probe.freeze()
    score.score()
    assert data.committed(score.OUTPUT)["all"]["rows"] == 14
    assert set(data.committed(score.OUTPUT)["all"]["models"]) == {
        "train_mode",
        "rate_mode",
        *probe.ARMS,
    }
    committed = data.committed(data.SEALED)
    committed["fits"] += 1
    data.SEALED.write_text(json.dumps(committed))
    with pytest.raises(ValueError, match="receipt"):
        score.score()
