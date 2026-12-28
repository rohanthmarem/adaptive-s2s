import numpy as np
import pytest

from adaptive_s2s import word_salience
from scripts import v6_scope_train as run


def sample():
    rng = np.random.default_rng(42)
    n = np.array([3, 4, 5, 4, 4, 6, 3, 4])
    speakers = np.repeat(np.array([4, 2, 3, 1]), 2)
    x = rng.normal(size=(sum(n), 5))
    y = np.zeros(len(x), dtype=np.uint8)
    y[np.r_[0, np.cumsum(n[:-1])] + 1] = 1
    x[:, 1] += 1.3 * y
    return x, n, speakers, y


def test_calibration_scores_are_produced_without_using_own_speaker():
    x, n, actors, y = sample()
    actual = run.leave_voice_out(x, n, actors, y)
    assert actual.shape == y.shape
    for actor in np.unique(actors):
        held = actors == actor
        words = np.repeat(held, n)
        h = word_salience.fit(x[~words], n[~held], y[~words])
        np.testing.assert_allclose(actual[words], h(x[words], n[held]))
        changed = y.copy()
        changed[words] = 1 - y[words]
        np.testing.assert_array_equal(
            run.leave_voice_out(x, n, actors, changed)[words], actual[words]
        )


def test_four_real_speakers_and_finite_evidence_required():
    x, n, s, y = sample()
    for fake in (np.ones_like(s), s[:-1], s.astype(float), s[None, :], s + 1):
        with pytest.raises(ValueError):
            run.leave_voice_out(x, n, fake, y)
    x[0] = np.nan
    with pytest.raises(ValueError):
        run.leave_voice_out(x, n, s, y)


def test_final_fit_is_distinct_from_calibration_and_replay_exact():
    x, n, s, y = sample()
    ledger = run.train(x, n, s, y)
    assert set(ledger) == {"beta", "bias", "mean", "sd", "oof", "calibration"}
    h, t = run.restore(ledger, x.shape[1])
    np.testing.assert_array_equal(h(x, n), word_salience.fit(x, n, y)(x, n))
    np.testing.assert_array_equal(ledger["oof"], run.leave_voice_out(x, n, s, y))
    assert t == word_salience.calibration(ledger["oof"], n, y).temperature
    assert float(ledger["calibration"][1]) == len(n)
    bad = dict(ledger)
    bad["beta"] = bad["beta"][:-1]
    with pytest.raises(ValueError):
        run.restore(bad, x.shape[1])
    bad = dict(ledger)
    bad["calibration"] = bad["calibration"].copy()
    bad["calibration"][0] = 30
    with pytest.raises(ValueError):
        run.restore(bad, x.shape[1])


def test_missing_utterance_replaced_by_silence_not_a_partial_word_choice():
    x, n, s, y = sample()
    h = run.train(x, n, s, y)
    mask = np.ones(len(n), bool)
    mask[[1, 3]] = False
    allpred = run.predict(h, x, n, np.ones_like(mask))
    actual = run.predict(h, x, n, mask)
    np.testing.assert_array_equal(allpred[np.repeat(mask, n)], actual[np.repeat(mask, n)])
    assert not actual[~np.repeat(mask, n)].any()
    assert np.isfinite(actual).all()
    with pytest.raises(ValueError):
        run.predict(h, x, n, mask[:-1])


def test_extraction_record_is_bound_to_audio_features_and_model_bytes(tmp_path):
    path = tmp_path / "head.npz"
    x, n, s, y = sample()
    weights = run.train(x, n, s, y)
    run.save(path, {"training": "first"}, weights)
    run.load(path, {"training": "first"})
    with pytest.raises(ValueError):
        run.load(path, {"training": "changed"})
    with path.open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError):
        run.load(path, {"training": "first"})
