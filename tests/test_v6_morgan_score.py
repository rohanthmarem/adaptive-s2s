import itertools

import numpy as np
import pytest

from scripts import v6_morgan_score as grade


def panels(n=5):
    speaker, cue, label, _ = np.indices((6, 3, 4, n)).reshape(4, -1)
    scores = np.zeros((3, 8, len(speaker), 8), np.float32)
    scores[..., np.arange(len(speaker)), grade.CLASSES[label]] = 3.5
    return speaker, cue, label, scores


def test_fixed_class_order_and_all_talker_accuracy():
    assert list(grade.CLASSES) == [0, 3, 5, 6]
    actor, _, y, x = panels()
    x[..., 1] = 4.0
    metrics = grade.metrics(x, y)
    assert metrics["accuracy"].shape == (3, 8, len(actor))
    assert metrics["accuracy"].all()
    assert metrics["activation"].all()
    assert metrics["valence"].all()
    assert not metrics["open"].any()
    loss = np.log(1 + 3 * np.exp(-3.5))
    np.testing.assert_allclose(metrics["nll"], loss, rtol=1e-6)
    np.testing.assert_allclose(grade.talkers(metrics["accuracy"], actor), np.ones(6))


def test_grouping_sums_posterior_mass_before_reading_the_sign():
    _, _, y, x = panels()
    x.fill(-12)
    x[..., grade.CLASSES] = np.log([0.23, 0.32, 0.11, 0.34])
    metrics = grade.metrics(x, y)
    np.testing.assert_equal(metrics["accuracy"][0, 0], y == 3)
    np.testing.assert_equal(metrics["activation"][0, 0], y < 2)
    np.testing.assert_equal(metrics["valence"][0, 0], y % 2 == 1)
    x.fill(2)
    np.testing.assert_equal(grade.metrics(x, y)["accuracy"][0, 0], y == 0)


def test_same_audio_repeated_over_draws_and_seeds_does_not_inflate_n():
    actors, _, y, x = panels()
    z = x.copy()
    z[..., grade.CLASSES] = 0
    result = grade.compare(grade.metrics(x, y), grade.metrics(z, y), actors)
    np.testing.assert_allclose(result["delta_by_talker"], 0.75)
    assert result["exact_p"] == 2 / 64
    np.testing.assert_allclose(result["drop_one_range"], [0.75, 0.75])
    np.testing.assert_allclose(result["interval"], [0.75, 0.75])
    assert result["passes"]
    zero = grade.compare(grade.metrics(x, y), grade.metrics(x, y), actors)
    assert zero["exact_p"] == 1
    assert not zero["passes"]


def test_equal_talker_weight_and_exact_randomization_including_ties():
    d = np.asarray([0.04, 0, 0.01, -0.01, 0, 0.03])
    refs = [np.abs(d @ sign) for sign in itertools.product((-1, 1), repeat=6)]
    assert grade.exact(d) == np.mean(np.greater_equal(refs, abs(d.sum()) - 1e-12))
    assert grade.exact(-d) == grade.exact(d)
    assert grade.exact(np.ones(6)) == 0.03125
    for bad in (np.ones(5), np.ones((6, 1)), np.full(6, np.nan)):
        with pytest.raises(ValueError):
            grade.exact(bad)


def test_single_seed_or_log_loss_regression_blocks_claim():
    actors, _, y, x = panels()
    b = x.copy()
    b[..., grade.CLASSES] = 0.0
    a = x.copy()
    a[2] = b[2]
    assert not grade.compare(grade.metrics(a, y), grade.metrics(b, y), actors)["passes"]
    a = x.copy()
    a[..., ::7, 1] = 9000
    a[..., ::7, grade.CLASSES[0]] = 7000
    assert not grade.compare(grade.metrics(a, y), grade.metrics(b, y), actors)["passes"]


def test_four_class_loss_stays_finite_for_large_scores_and_rejects_nonfinite_input():
    _, _, y, x = panels()
    x[:, :, :, 0] = 10000.0
    assert np.isfinite(grade.metrics(x, y)["nll"]).all()
    for scores, labels in (
        (x[:, :, :-1], y),
        (x[0], y),
        (x[..., 1:], y),
        (x, y + 1),
        (x, y.astype(float)),
        (np.full_like(x, np.nan), y),
    ):
        with pytest.raises(ValueError):
            grade.metrics(scores, labels)


def test_talker_summary_is_balanced_and_reports_cue_contexts():
    actors, cue, y, x = panels(n=25)
    turns = np.tile(np.arange(300), (8, 6))
    yhat = x.copy()
    yhat[..., actors == 1, :] = 0
    item = grade.summary(yhat, actors, cue, y, turns)
    assert item["accuracy"] == pytest.approx(0.875)
    assert item["accuracy_by_actor"] == pytest.approx([1, 0.25, 1, 1, 1, 1])
    assert item["by_cue"] == pytest.approx([0.875] * 3)
    assert item["by_class"] == pytest.approx([1, 5 / 6, 5 / 6, 5 / 6])
    assert item["first"] == pytest.approx(1.0)
    assert item["seed_ensemble"] == pytest.approx(0.875)
    with pytest.raises(ValueError):
        grade.summary(x, actors, cue, y, np.full_like(turns, 0))


def test_transfer_gates_require_all_preregistered_controls():
    passing = {"passes": True}
    contrasts = {k: passing for k in grade.CFG["comparisons"]}
    assert grade.gate(contrasts) == {"primary": True, "history": True, "width": True}
    assert grade.gate(contrasts | {"mv_continued": {"passes": False}}) == {
        "primary": True,
        "history": True,
        "width": False,
    }
    assert grade.gate(contrasts | {"foreign": {"passes": False}}) == {
        "primary": True,
        "history": False,
        "width": True,
    }
    assert not any(grade.gate(contrasts | {"guided_medium232": {"passes": False}}).values())
    contrasts.pop("wide_delta")
    with pytest.raises(ValueError):
        grade.gate(contrasts)


def test_audit_catches_static_or_first_prediction_contamination():
    part = {"rounds": np.tile(np.arange(10), (8, 1))}
    sample = np.zeros((3, 4, 8, 10, 8), "f")
    sample[:, 0, :, 1:, 1] = 3
    grade.audit(sample, part)
    for cond, turn in ((0, 0), (1, 0), (2, 3), (3, 2)):
        bad = sample.copy()
        bad[2, cond, 4, turn, 1] = 0.01
        with pytest.raises(ValueError):
            grade.audit(bad, part)


def test_columns_for_missing_cues_or_targets_never_score():
    actors, cue, y, x = panels(n=25)
    order = np.tile(np.arange(300), (8, 6))
    for a, c, t in ((actors, cue * 0, y), (actors, cue, y * 0), (actors * 0, cue, y)):
        with pytest.raises(ValueError):
            grade.summary(x, a, c, t, order)
