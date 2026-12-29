import numpy as np
import pytest

from scripts import v6_persian_probe_score as score


def observations():
    labels = np.array([0, 1, 2, 3, 4, 5, 3, 3, 3, 3, 3, 3])
    speakers = np.arange(len(labels)) % 3
    choices = np.stack([labels, np.full_like(labels, 3), np.full_like(labels, 4)])
    prob = np.eye(6, dtype=np.float32)[choices] * 0.94 + 0.01
    return prob, labels, speakers


def test_report_uses_out_of_fold_support_not_unweighted_fold_recall_or_ensembled_argmax():
    p, y, a = observations()
    metrics, pairs = score.analyze(p, y, a)
    assert metrics["accuracy"] == pytest.approx((12 + 7 + 1) / 36)
    assert metrics["uar"] == pytest.approx((1 + 1 / 6 + 1 / 6) / 3)
    assert metrics["seed_uar"] == pytest.approx([1, 1 / 6, 1 / 6])
    expected = (1 + 7 / 12 * 14 / 19 + 1 / 12 * 2 / 13) / 3
    assert metrics["wf1"] == pytest.approx(expected)
    assert metrics["nll"] == pytest.approx(-(20 * np.log(0.95) + 16 * np.log(0.01)) / 36)
    assert np.sum(metrics["confusion"]) == 36
    np.testing.assert_array_equal(pairs[:, :, 0].sum(0), [1, 1, 1, 7, 1, 1])
    assert pairs[:, :, 1].sum() == pytest.approx(20 / 3)


def test_unobserved_missing_label_is_never_silently_zeroed():
    x, y, a = observations()
    y[5] = 3
    with pytest.raises(ValueError):
        score.analyze(x, y, a)


@pytest.mark.parametrize(
    "problem",
    [
        "shape",
        "bad_target",
        "range",
        "neg_speaker",
        "empty",
        "speaker_count",
        "unnormalized",
        "nan",
        "float",
        "int",
    ],
)
def test_score_refuses_invalid_probabilities_and_census(problem):
    x, y, a = observations()
    if problem == "shape":
        x = x[:, :-1]
    if problem == "bad_target":
        y[-1] = 6
    if problem == "range":
        x[0, 0, :2] = [-0.01, 0.97]
    if problem == "neg_speaker":
        a[-1] = -1
    if problem == "empty":
        x, y, a = x[:, :0], y[:0], a[:0]
    if problem == "speaker_count":
        a = a[:-1]
    if problem == "unnormalized":
        x = x / 1.03
    if problem == "nan":
        x[0, 0, 0] = np.nan
    if problem == "float":
        y = y.astype(float)
    if problem == "int":
        x = x.astype(int)
    with pytest.raises(ValueError):
        score.analyze(x, y, a)


def test_comparison_matches_fixed_speaker_draws_and_uses_unrounded_seed_gains():
    x, y, a = observations()
    other = score.analyze(x, y, a)
    primary = score.analyze(np.repeat(x[:1], 3, axis=0), y, a)
    weights = np.ones((100, 3), dtype=int)
    delta = score.compare(primary, other, weights)
    assert delta["delta"] == pytest.approx(5 / 9)
    assert delta["interval"] == pytest.approx([5 / 9, 5 / 9])
    assert delta["seed"] == pytest.approx([0, 5 / 6, 5 / 6])
    assert not score.passed(delta)
    assert score.passed({"delta": 0.02, "interval": [0.001, 0.07], "seed": [0.001, 0.005, 0.054]})
    assert not score.passed(
        {"delta": 0.0199999, "interval": [0.001, 0.07], "seed": [0.01, 0.02, 0.03]}
    )
    assert not score.passed({"delta": 0.02, "interval": [0, 0.07], "seed": [0.01, 0.02, 0.03]})


def test_out_of_fold_trial_replay_and_score_across_all_ten_speaker_partitions(
    tmp_path, monkeypatch
):
    import time

    import torch

    from scripts import v6_persian as data
    from scripts import v6_persian_fit as fit
    from scripts import v6_persian_teacher as source

    entries = [
        data.Entry(f"{i}-{j}", str(i), data.AXES[j], "train") for i in range(10) for j in range(6)
    ]
    features = {"a": np.random.default_rng(10).normal(size=(60, 7)).astype(np.float32)}
    monkeypatch.setattr(fit, "ROOT", tmp_path)
    monkeypatch.setattr(source, "PRED", tmp_path / "receipt")
    monkeypatch.setattr(source, "RESULT", tmp_path / "scores")
    monkeypatch.setattr(source, "views", lambda: (features, entries, {}))
    monkeypatch.setattr(fit, "committed", lambda path: {})
    monkeypatch.setattr(fit, "marker", lambda: {"seed": 0})
    monkeypatch.setitem(fit.CFG, "arms", {"mv_wide": ["a"], "gated": ["a"]})
    monkeypatch.setitem(fit.CFG, "protocols", {"speaker": fit.CFG["protocols"]["speaker"]})
    monkeypatch.setitem(fit.original.RECIPE, "epochs", 1)
    monkeypatch.setattr(fit.probe, "project", lambda x, names, train: x[names[0]])
    monkeypatch.setitem(score.RULE["uncertainty"], "draws", 101)
    with torch.random.fork_rng(devices=[]):
        assert fit.collect(time.monotonic() - 1) is None
        rows, held, report = fit.collect(time.monotonic() + 120)
        assert report["fits"] == 60 and len(held["speaker"]["gated"]) == 10
        assert fit.collect(refit=True)[2] == report
        outcome = score.evaluate(rows, held["speaker"], "speaker")
    assert outcome["gated_minus"]["mv_wide"]["interval"] == [0, 0]
    assert not outcome["passed"]
    assert all(item["shared_fit_test_speakers"] == 0 for item in outcome["folds"])
    assert outcome["by_class"] == [10] * 6
    assert outcome["speakers"] == 10
    held["speaker"]["gated"][4] = held["speaker"]["gated"][3]
    with pytest.raises(ValueError):
        score.evaluate(rows, held["speaker"], "speaker")
