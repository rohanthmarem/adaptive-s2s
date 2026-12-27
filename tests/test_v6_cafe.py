import numpy as np
import pytest

from scripts import v6_cafe as cafe
from scripts import v6_cafe_probe as probe


def test_full_factorial_index_requires_the_canonical_files_once():
    manifest = cafe.design()
    names = [row.file for row in manifest]
    assert len(names) == len(set(names)) == 936
    assert "Colère/Fort/09-C-2-6.wav" in names
    assert "Neutre/01-N-1-1.wav" in names
    cafe.inventory(names[::-1] + ["readme.txt"])
    for bad in [names[:-1], names + [names[-1]], names + ["../hidden.wav"]]:
        with pytest.raises(ValueError):
            cafe.inventory(bad)


def test_pairs_and_rectangular_train_hold_separation():
    left, right = cafe.pairs()
    rows = cafe.design()
    assert len(left) == len(right) == 432
    assert len(set(left) | set(right)) == 864
    for a, b in zip(left, right, strict=True):
        x, y = rows[a], rows[b]
        assert (x.level, y.level) == (1, 2)
        assert (x.actor, x.script, x.emotion) == (y.actor, y.script, y.emotion)
    seen = []
    for train, held in cafe.cuts():
        assert (len(train), len(held)) == (240, 24)
        for key in ("script", "actor"):
            known = {getattr(rows[left[i]], key) for i in train}
            assert all(getattr(rows[left[i]], key) not in known for i in held)
        seen.extend(held)
    assert sorted(seen) == list(range(432))


def test_gain_equalization_preserves_ratios_and_rejects_silence():
    signal = np.array([0.1, 0.4, -0.2, 0.01], "f")
    leveled = cafe.level(signal)
    assert leveled.dtype == np.float32
    assert np.sqrt(np.mean(leveled**2)) == pytest.approx(0.05)
    np.testing.assert_allclose(leveled, cafe.level(signal * 20), atol=1e-7)
    for bad in [np.zeros(19), np.arange(0), np.array([np.nan]), np.ones((2, 2))]:
        with pytest.raises(ValueError):
            cafe.level(bad)


def test_temporal_summary_uses_each_full_sequence_and_avoids_remainder():
    bank = {"states": np.array([[0, 1], [4, 5], [12, 17]], dtype="f"), "lengths": np.array([2, 1])}
    np.testing.assert_allclose(probe.describe(bank), [[2, 3, 2, 2], [12, 17, 0, 0]])
    bank["lengths"] = np.array([1, 1])
    with pytest.raises(ValueError):
        probe.describe(bank)


def test_ridge_ranker_is_symmetric_and_does_not_fit_on_held_scales():
    train = np.array([0, 1])
    test = np.array([2, 3])
    weak = np.zeros((4, 2))
    strong = np.array([[1.0, 0.1], [2.0, -0.2], [3.0, 0.2], [5.0, 0.0]])
    out = probe.rank(weak, strong, train, test)
    assert (out > 0).all()
    flipped = strong.copy()
    flipped[3] = [0, 1e7]
    assert probe.rank(weak, flipped, train, test)[0] == pytest.approx(out[0])
    np.testing.assert_allclose(probe.rank(strong, weak, train, test), out)
    np.testing.assert_allclose(probe.rank(weak, weak, train, test), [0, 0])
    with pytest.raises(ValueError):
        probe.rank(weak, strong, train, np.array([0, 3]))


def test_closed_pair_outputs_and_paired_interval():
    scores = np.array([1.0, 0.0, -1.0, 1e-8])
    np.testing.assert_array_equal(probe.credit(scores), [1.0, 0.5, 0.0, 0.5])
    with pytest.raises(ValueError):
        probe.credit(np.array([np.nan]))
    actors = np.repeat(np.arange(12), 36)
    scripts = np.tile(np.repeat(np.arange(6), 6), 12)
    assert probe.crossed(np.ones(432), actors, scripts) == [1.0, 1.0]
    with pytest.raises(ValueError):
        probe.crossed(np.ones(431), actors[:-1], scripts[:-1])


def test_reference_aggregation_keeps_seeds_and_speakers_distinct():
    y = np.array([0, 1, 0, 1])
    actors = np.array([0, 0, 1, 1])
    predictions = np.array([[0, 0, 0, 1], [0, 0, 1, 1]])
    mean, hits = probe.class_scores(y, actors, predictions)
    assert mean["WA"] == 0.625
    np.testing.assert_array_equal(hits, [1, 0, 0.5, 1])
    with pytest.raises(ValueError):
        probe.class_scores(y, actors, predictions[0])


def test_rank_indices_have_no_negative_aliases():
    values = np.arange(8).reshape((4, 2))
    for invalid in [np.array([-1]), np.array([4]), np.array([False]), np.array([[2]])]:
        with pytest.raises(ValueError):
            probe.rank(values, values, np.array([3]), invalid)


def test_reference_fold_replay_pools_each_recording_once(tmp_path, monkeypatch):
    from scripts import v6_language_fit as fit

    monkeypatch.setitem(fit.RECIPE, "epochs", 1)
    monkeypatch.setitem(fit.RECIPE, "hidden", 4)
    monkeypatch.setitem(fit.RECIPE, "batch", 128)
    actors, y = probe.labels()
    lengths = 1 + np.arange(len(y)) % 3
    states = np.eye(7, dtype=np.float16)[np.repeat(y, lengths)]
    path = tmp_path / "frames.npz"
    np.savez(path, states=states, lengths=lengths)
    for mode in ("clip", "speaker"):
        payload = probe.category(path, mode, 123)
        cuts = list(probe.data.folds(actors, 123, mode))
        probe.metrics.check(payload, cuts, 7)
        assert np.all(payload["fit"][:, 0] == 1)
        np.testing.assert_array_equal(np.sort(payload["held"]), np.arange(len(y)))
        payload["held"] = np.roll(payload["held"], 1)
        with pytest.raises(ValueError):
            probe.metrics.check(payload, cuts, 7)


def test_matched_level_control_uses_only_duration(tmp_path):
    left, right = cafe.pairs()
    x = np.ones((936, 2), dtype="f")
    x[left, 1] = 0
    path = tmp_path / "energy.npz"
    np.savez(path, states=x, lengths=np.ones(936, dtype="i"))
    assert np.all(probe.margins("duration_rms", "recorded", path)["margin"] > 0)
    assert np.all(probe.margins("duration_rms", "leveled", path)["margin"] == 0)
    x[right, 0] = 0
    np.savez(path, states=x, lengths=np.ones(936, dtype="i"))
    assert np.all(probe.margins("duration_rms", "leveled", path)["margin"] > 0)


def test_feature_cache_cannot_mix_source_or_level(tmp_path, monkeypatch):
    monkeypatch.setattr(cafe, "ROOT", tmp_path)
    monkeypatch.setattr(cafe, "committed", lambda path: "sealed")
    path = cafe.path("causal42", "recorded")
    meta = {"arm": "causal42", "method": "recorded", "inputs": "sealed"}
    cafe.save(path, meta, {"states": np.ones((10, 4))})
    assert cafe.verified("causal42", "recorded") == path
    for field in ("method", "inputs", "arm"):
        cafe.save(path, meta | {field: "changed"}, {"states": np.ones((10, 4))})
        with pytest.raises(ValueError):
            cafe.verified("causal42", "recorded")
    cafe.save(path, meta, {"states": np.ones((10, 4))})
    with path.open("ab") as out:
        out.write(b"extra")
    with pytest.raises(ValueError):
        cafe.verified("causal42", "recorded")


def test_prespecified_width_and_baseline_contrasts(monkeypatch):
    monkeypatch.setitem(probe.STATS, "draws", 5)
    actors = np.array([1, 2, 1, 2])
    outcomes = {arm: np.zeros(4) for arm in probe.ARMS}
    outcomes["wide"] = np.array([1.0, 1.0, 0.0, 1.0])
    comparisons = probe.contrasts(outcomes, actors)
    assert comparisons["wide_minus_continued"]["delta"] == 0.75
    assert comparisons["wide_minus_continued"]["wins"] == 2
    assert len(comparisons) == 19
