import itertools

import numpy as np
import pytest
from scipy.special import softmax

from scripts import v6_subesco as corpus
from scripts import v6_subesco_predict as inference
from scripts import v6_subesco_score as scoring


def test_relative_level_pitch_and_clock_control():
    frames = np.zeros((8, 42), np.float32)
    frames[:, 33] = [1, 2, 3, 4, 5, 6, 7, 8]
    frames[:, 36] = [-1, 1, 1, -1, -1, -1, -1, -1]
    features = inference.summaries(frames, np.array([1, 1]))
    assert features.shape == (2, 9)
    np.testing.assert_allclose(features[0], [1, 2.5, 0.5, 2, 3, 1, 0, 1, 1])
    np.testing.assert_allclose(features[1], [1, 0, 0, 0, 0, 1, 0, 1, 1])
    with pytest.raises(ValueError):
        inference.summaries(frames, np.array([1, 2]))


def test_listener_control_merges_calm_as_probability_mass():
    targets = np.eye(8)
    result = inference.marginal(targets)
    assert result.shape == (8, 7)
    assert np.array_equal(result.argmax(1), [0, 1, 2, 3, 4, 5, 4, 6])
    with pytest.raises(ValueError):
        inference.marginal(targets + 0.01)


def test_development_only_soft_targets_global_scaling():
    x = np.array([[0, 0], [0, 0], [2, 0], [2, 0], [2, 0]], dtype=float)
    p = np.full((5, 7), 0.02)
    p[:2, 0] = 0.88
    p[2:, 1] = 0.88
    weights = np.array([0.25, 0.25, 1 / 6, 1 / 6, 1 / 6])
    fit = inference.fit(x, p, weights)
    base = fit(np.array([[0, 0], [2, 0]]))
    more = fit(np.array([[0, 0], [2, 0], [20000, -200000]]))
    np.testing.assert_allclose(more[:2], base)
    np.testing.assert_allclose(softmax(base, axis=1), p[[0, 2]], atol=0.01)
    with pytest.raises(ValueError):
        inference.fit(x, p, weights * 2)


def test_separate_frozen_readouts():
    x = np.stack([np.arange(8), np.zeros(8)]).astype(float)
    raw = {"listener": x, "actor": -x}
    m = inference.reduce(raw, 2)
    expected = softmax(x, axis=1)
    p = softmax(m["listener"], axis=1)
    np.testing.assert_allclose(p[:, 4], expected[:, 4] + expected[:, 6])
    assert m["listener"][0].argmax() == 6 and m["actor"][0].argmax() == 0
    with pytest.raises(ValueError):
        inference.reduce(dict(raw, id=np.array([2, 4])), 2)


def setup_grid():
    names = [f"F_12_TITHI_S_1_{e.upper()}_TAKE_1.wav" for e in corpus.SPEC["emotions"]]
    keys = [corpus.parse(k) for k in names]
    votes = np.eye(7)
    votes[6] = votes[5]
    votes[3] = 0.5 * (votes[3] + votes[4])
    return keys, votes


def test_two_independent_listeners_and_one_to_one_alignment():
    keys, votes = setup_grid()
    rows = []
    for i, row in enumerate(keys):
        a, b = np.repeat(np.arange(7), (votes[i] * 2).astype(int))
        rows.extend([(row, "r1", "M", int(a)), (row, "r2", "F", int(b))])
    result = scoring.match(keys, list(reversed(rows)))
    np.testing.assert_array_equal(result, votes)
    for malformed in [
        rows[:-1],
        rows + [rows[0]],
        rows[:-1] + [rows[-2]],
        rows[:-1] + [(keys[-1], "r3", "M", 0)],
        rows[:-1] + [(keys[-1], "r1", "F", 0)],
    ]:
        with pytest.raises(ValueError):
            scoring.match(keys, malformed)


def test_21_directed_contrasts_reject_ties_and_duplicate_plurality():
    keys, votes = setup_grid()
    pairs = scoring.pair_grid(keys, votes)
    assert pairs.shape == (14, 4)
    x = votes * 3
    pred = {"actor": np.eye(7), "listener": x}
    metrics = scoring.measure(keys, votes, pairs, pred)
    assert np.isnan(metrics["majority_accuracy"][3])
    assert metrics["plurality"][3] == 0.5
    assert metrics["majority_accuracy"][6] == 1
    assert metrics["actor_accuracy"].mean() == 1
    assert metrics["listener_pair_direction"][0] == 1
    assert np.isfinite(metrics["neutral_false_alarm"]).sum() == 1
    tie = scoring.measure(keys, votes, pairs, {k: np.zeros_like(v) for k, v in pred.items()})
    assert tie["listener_pair_direction"][0] == 0
    flipped = scoring.measure(keys, votes, pairs, dict(pred, listener=-x))
    assert flipped["listener_pair_direction"][0] == 0
    with pytest.raises(ValueError):
        scoring.pair_grid(keys[:-1], votes[:-1])


def test_same_actor_sentences_and_repetitions_required():
    keys, votes = setup_grid()
    for field, value in [
        ("actor", "F_ANOTHER"),
        ("repetition", 2),
        ("sentence", 2),
        ("emotion", 2),
    ]:
        changed = keys.copy()
        changed[0] = keys[0]._replace(**{field: value})
        with pytest.raises(ValueError):
            scoring.pair_grid(changed, votes)


def test_two_way_draws_permit_new_speaker_and_sentence_combinations():
    speakers, lines = map(np.asarray, zip(*itertools.product(range(4), range(5))))
    checker = scoring.Crossed(speakers, lines, np.random.default_rng(7), 200)
    series = np.asarray(lines, dtype=float)
    observed = checker.difference(series)
    assert observed["delta"] == 2
    assert observed["ci"] == [2.0, 2.0]
    assert observed["crossed"]["ci"][0] < 2 < observed["crossed"]["ci"][1]
    series[lines == 2] = np.nan
    assert checker.difference(series)["delta"] == 2
    with pytest.raises(ValueError):
        checker.difference(series[:-1])


def test_unbalanced_pair_population_is_pooled():
    actors = np.array([0, 0, 0, 1])
    lines = np.array([1, 1, 1, 1])
    result = scoring.Crossed(actors, lines, np.random.default_rng(7), 1000).difference(
        np.array([0, 0, 0, 1], float)
    )
    assert result["delta"] == 0.25
    assert result["ci"] == [0, 1]
    assert result["crossed"]["ci"] == [0, 1]


def test_original_published_column_names_and_adjectives(monkeypatch):
    header = dict(
        zip(
            "ABCDEFG",
            ["Rater_Id", "Rater_Gender", "Speaker_Id", "Speaker_Gender", "File_Name", "Audio_Emotion", "Rated_Emotion"],
            strict=True,
        )
    )
    entry = {
        "A": "12345",
        "B": "Female",
        "C": "21234",
        "D": "Male",
        "E": "M_03_ILIAS_S_7_ANGRY_5.wav",
        "F": "ANGRY",
        "G": "SAD",
    }
    monkeypatch.setattr(scoring, "worksheet", lambda _: [("sheet", header), ("sheet", entry)])
    parsed = list(scoring.records(None))
    assert parsed == [
        (corpus.parse(entry["E"]), "12345", "F", corpus.SPEC["emotions"].index("sadness"))
    ]
    entry["F"] = "HAPPY"
    with pytest.raises(ValueError, match="Intended"):
        list(scoring.records(None))
    header["H"] = header["G"]
    with pytest.raises(ValueError, match="header"):
        list(scoring.records(None))
