from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def score(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from scripts import v6_listener_score

    return v6_listener_score


def test_binary_cross_entropy_contains_both_outcomes_and_excludes_boredom(score):
    actor = np.zeros((4, 7))
    actor[:, 0] = 1
    live = np.log(np.array([[0.4] + [0.1] * 6] * 4))
    votes = np.array([0, 0.5, 1, 0.5])
    labels = np.array([0, 0, 0, -1])
    out = score.german_metrics(actor, live, labels, votes)
    expected = -np.log([0.6, np.sqrt(0.24), 0.4])
    np.testing.assert_allclose(out["binary_ce"][:3], expected)
    assert np.isnan(out["binary_ce"][3])
    assert out["actor_accuracy"].tolist() == [1, 1, 1, 0]
    assert np.isclose(out["absolute_error"][1], 0.1)


def test_intended_emotion_probability_is_not_peak_confidence(score):
    live = np.zeros((3, 7))
    live[0, 0] = 1000
    live[1, 1] = 1000
    out = score.german_metrics(live, live, np.array([1, 1, 1]), np.array([1.0, 0.0, 0.5]))
    np.testing.assert_allclose(out["binary_ce"][:2], [1000.0, 1000.0 - np.log(6)])
    with pytest.raises(ValueError):
        score.german_metrics(live, live, np.array([1, 1, 1]), np.array([1.0, 0.0, -0.2]))


def test_german_coding_keeps_the_unrepresented_category_explicit(score):
    paths = ["wav/03a01Wa.wav", "wav/03a01La.wav"]
    rows = [
        {"file": f, "emotion": e, "emotion.confidence": ".45"}
        for f, e in zip(paths, ["anger", "boredom"], strict=True)
    ]
    labels, confidence = score.german_table(paths, list(reversed(rows)))
    assert labels.tolist() == [0, -1]
    assert np.allclose(confidence, 0.45)
    for bad in (rows[:1], rows + rows[:1], [rows[0] | {"emotion": "sadness"}, rows[1]]):
        with pytest.raises(ValueError):
            score.german_table(paths, bad)


def test_calibration_includes_last_bin_and_uses_vote_share(score):
    predictions = np.array([0.01, 0.04, 0.2, 0.3, 1.0])
    agreement = np.array([0.55, 0.5, 0, 0.7, 1.0])
    assert score.calibration(predictions, agreement) == pytest.approx(0.32)
    assert score.calibration(np.array([0.0, 1.0]), np.array([1.0, 0.0])) == pytest.approx(1.0)


def test_cluster_resampling_keeps_pairs_and_preserves_clip_weighting(score):
    groups = np.array(["one", "one", "two"])
    sample = score.Resample(groups, np.random.default_rng(0), 1000)
    mean, rep = sample.draw(np.array([0.1, 0.3, 0.8]))
    assert np.isclose(mean, 0.4)
    assert set(rep.round(5)) == {0.2, 0.4, 0.8}
    _, delta = sample.draw(np.array([0.1, 0.3, 0.8]) - np.array([0.2, 0.4, 0.9]))
    np.testing.assert_allclose(delta, -0.1)
    with pytest.raises(ValueError):
        sample.draw(np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        sample.draw(np.full(3, np.nan))


def test_cluster_statistics_average_per_seed_losses_without_averaging_probabilities(score):
    raw = np.array([[0.1, 0.9], [0.6, 0.4]])
    losses = -np.log(raw)
    mean = score.average([{"ce": row} for row in losses])["ce"]
    np.testing.assert_allclose(mean, -np.log(np.sqrt(raw.prod(axis=0))))
    assert np.all(mean > -np.log(raw.mean(0)))


def test_strict_promotion_requires_each_control(score):
    valid = {
        name: {"listener_ce": {"delta": -0.02}, "actor_accuracy": {"delta": -0.009}}
        for name in score.DOMAINS
    }
    valid["emodb"] = {"binary_ce": {"delta": -0.001}}
    valid["equal_domain"] = {"listener_ce": {"ci": [-0.03, -0.0001]}}
    assert all(score.gate(valid).values())
    valid["ravdess"]["listener_ce"]["delta"] = 0.0
    valid["italian"]["actor_accuracy"]["delta"] = -0.011
    valid["emodb"]["binary_ce"]["delta"] = 0.001
    valid["equal_domain"]["listener_ce"]["ci"][1] = 0.0
    assert not any(score.gate(valid).values())


def test_comparison_gives_every_corpus_equal_mass_despite_different_sizes(score):
    rng = np.random.default_rng(0)
    panels = {}
    first = {}
    second = {}
    for domain, n, loss in zip(score.DOMAINS, [48, 2, 10], [1.0, 3.0, 8.0], strict=True):
        panels[domain] = score.Resample(np.arange(n) % 2, rng, 100)
        first[domain] = {"listener_ce": np.full(n, loss)}
        second[domain] = {"listener_ce": np.zeros(n)}
    change = score.contrasts(first, second, panels)
    assert change["equal_domain"]["listener_ce"] == {"delta": 4.0, "ci": [4.0, 4.0], "valid": 100}
    first["cremad"]["listener_ce"][0] = np.nan
    with pytest.raises(ValueError):
        score.contrasts(first, second, panels)
