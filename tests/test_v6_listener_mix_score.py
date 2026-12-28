from itertools import product

import numpy as np
import pytest

from scripts import v6_listener_mix_score as score

Recording = score.engine.held.Recording


def test_same_word_same_actor_contrasts_only():
    rows = [
        Recording(who, sentence, 0)
        for who, sentence in [
            ("one", 1),
            ("two", 1),
            ("one", 2),
            ("one", 1),
            ("one", 1),
            ("one", 1),
        ]
    ]
    votes = np.eye(7)[[1, 2, 2, 1, 3, 4]]
    votes[5] = np.full(7, 1 / 7)
    assert score.pairs(rows, votes).tolist() == [[0, 4, 1, 3], [3, 4, 1, 3]]
    with pytest.raises(ValueError):
        score.pairs(rows, votes * 3)
    with pytest.raises(ValueError):
        score.pairs(rows[:2], votes[:2])


def test_likelihood_uses_votes_and_distinguishes_absolute_from_relative_fit():
    rows = [Recording("person", 1, k) for k in (2, 3)]
    votes = np.eye(7)[[1, 2]] * 2 / 3 + np.eye(7)[[0, 0]] / 3
    pair = score.pairs(rows, votes)
    logits = np.zeros((2, 7))
    logits[:, 0] = 10
    logits[0, 1] = 2
    logits[1, 2] = 3
    out = score.albemo(rows, votes, pair, {"actor": np.eye(7)[[2, 3]], "listener": logits})
    assert np.allclose(out["listener_ce"], np.log(np.exp(logits).sum(1)) - (votes * logits).sum(1))
    assert np.all(out["actor_accuracy"] == 1)
    assert np.all(out["majority_accuracy"] == 0)
    assert np.allclose(out["top1_agreement"], 1 / 3)
    assert np.all(out["listener_pair_direction"] == 1)
    assert np.all(out["listener_pair_both"] == 0)


def test_radio_posterior_is_conditional_on_six_released_categories():
    y = np.array(score.SIX)
    q = np.eye(7)[y] * 3
    q[:, 1] = 1000
    result = score.shemo(y, {"listener": q})
    assert result["accuracy"].min() == 1
    assert np.allclose(result["requested_nll"], np.log(1 + 5 * np.exp(-3)))
    with pytest.raises(ValueError):
        score.shemo(np.ones_like(y), {"listener": q})


def test_actor_flip_counts_dependencies_not_clips():
    actors = np.repeat(np.arange(10), 42)
    d = np.ones(len(actors))
    assert score.exact_actor_p(d, actors) == pytest.approx(2 / 1024)
    assert score.exact_actor_p(np.zeros_like(d), actors) == 1
    d[actors >= 5] = -2
    d[actors < 5] = 2
    assert score.exact_actor_p(d, actors) == 1
    d[0] = np.nan
    with pytest.raises(ValueError):
        score.exact_actor_p(d, actors)


def test_balanced_recall_rejects_missing_classes_and_reports_empty_resamples():
    actors = np.array([2, 1, 1, 1, 1])
    labels = np.array([0, 2, 2, 2, 2])
    hits = np.array([0.0, 1.0, 1.0, 1.0, 1.0])
    rng = np.random.default_rng(456)
    r = score.SpeakerRecall(actors, labels, {0, 2}, rng, 1000)
    assert r.describe(hits) == {"balanced_recall": 0.5, "class_recall": [0.0, 1.0]}
    d = r.difference(hits)
    assert d["delta"] == 0.5 and d["ci"] == [0.5, 0.5] and 405 < d["valid"] < 595
    with pytest.raises(ValueError):
        score.SpeakerRecall(actors, labels, range(3), rng, 1000)


def test_all_conditions_are_needed():
    a = {
        "effects": {
            k: {
                "listener_ce": {
                    "delta": -0.05,
                    "ci": [-0.08, -0.01],
                    "crossed": {"ci": [-0.08, -0.02]},
                    "actors": {"lower": 8},
                    "actor_p": 0.04,
                },
                "majority_accuracy": {"delta": -0.02},
            }
            for k in score.SPEC["primary_comparisons"]
        }
    }
    b = {
        "effects": {
            k: {"balanced_recall": {"delta": 0.03, "ci": [0.01, 0.04]}}
            for k in score.GATE["secondary"]["against"]
        }
    }
    c = {"results": {score.PRIMARY: {"delta": 0.025}}}
    assert score.gates(a, b, c)["passed"]
    assert not score.gates(a, b, c)["default_changed"]
    for row in a["effects"].values():
        for block, key, value in (
            (row["listener_ce"], "actor_p", 0.05),
            (row["listener_ce"]["actors"], "lower", 7),
            (row["listener_ce"]["crossed"], "ci", [-0.05, 0]),
            (row["listener_ce"], "ci", [-0.05, 0]),
            (row["listener_ce"], "delta", -0.04999),
            (row["majority_accuracy"], "delta", -0.02001),
        ):
            old = block[key]
            block[key] = value
            assert not score.gates(a, b, c)["passed"]
            block[key] = old
    for row in b["effects"].values():
        row["balanced_recall"]["ci"][0] = 0.0
        assert not score.gates(a, b, c)["passed"]
        row["balanced_recall"]["ci"][0] = 0.01
    c["results"][score.PRIMARY]["delta"] = 0.02501
    assert not score.gates(a, b, c)["passed"]


def test_three_seeds_are_averaged_after_cross_entropy(monkeypatch):
    rows = [Recording(actor, s, k) for actor, s, k in product(range(10), range(6), range(7))]
    labels = np.array([r.emotion for r in rows])
    votes = np.eye(7)[labels]

    def outputs(name, language, record):
        matrix = votes * float(name)
        return {"listener": matrix, "actor": matrix}

    monkeypatch.setattr(score.engine, "outputs", outputs)
    data = {"suite": {score.PRIMARY: ["1", "3", "5"], "control": ["0"]}}
    result = score.analysis("albemo", rows, votes, data, np.random.default_rng(435))
    assert result["pairs"] == 1260 and result["actors"] == 10
    assert np.isclose(
        result["means"][score.PRIMARY]["listener_ce"],
        np.log(1 + 6 * np.exp(-np.array([1.0, 3.0, 5.0]))).mean(),
    )
    assert result["effects"]["control"]["listener_ce"]["actor_p"] == pytest.approx(2 / 1024)
    assert result["effects"]["control"]["listener_ce"]["crossed"]["ci"][1] < 0
    assert result["means"][score.PRIMARY]["listener_pair_both"] == 1


def test_no_phantom_seventh_class_in_radio(monkeypatch):
    rows = [Recording(actor, 1, k) for actor, k in product(range(12), score.SIX)]
    votes = np.eye(7)[[r.emotion for r in rows]]

    def outputs(name, language, record):
        return {"listener": votes * float(name), "actor": votes}

    monkeypatch.setattr(score.engine, "outputs", outputs)
    data = {"suite": {score.PRIMARY: ["1", "3", "5"], "control": ["0"]}}
    result = score.analysis("shemo", rows, None, data, np.random.default_rng(436))
    assert result["means"][score.PRIMARY]["balanced_recall"] == 1
    assert result["effects"]["control"]["balanced_recall"]["delta"] == pytest.approx(5 / 6)
