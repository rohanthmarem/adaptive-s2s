import numpy as np
import pytest

from scripts import v6_italian_score as score


def labels():
    y = np.arange(14) % 7
    d = np.eye(7)[y]
    d[7] = [0.4, 0.4, 0.2, 0, 0, 0, 0]
    d[8] = [0.2, 0, 0.8, 0, 0, 0, 0]
    return score.Annotations(y, d, np.repeat(np.arange(7), 2), np.array(["test"] * 14))


def test_log_scores_and_human_agreement():
    annot = labels()
    result = score.metrics(annot, np.zeros((14, 7)), np.zeros((14, 7)))
    assert result["cross_entropy"] == pytest.approx(np.log(7))
    assert result["expected_agreement"] == pytest.approx(1 / 7)
    assert result["accuracy_expressed"] == pytest.approx(1 / 7)
    assert result["uar_expressed"] == pytest.approx(1 / 7)
    assert result["uar_plurality"] == pytest.approx(1 / 7)
    assert result["mean_rater_brier"] == pytest.approx(6 / 7)
    assert result["brier"] < result["mean_rater_brier"]
    assert result["tied_plurality_coverage"] == 1.0


def test_independent_actor_and_listener_logits_with_first_winner_ties():
    ann = labels()
    result = score.metrics(
        ann, np.eye(7)[ann.expressed], np.roll(np.eye(7)[ann.expressed], 1, axis=1)
    )
    assert result["accuracy_expressed"] == 1.0
    assert result["accuracy_plurality"] == pytest.approx(1 / 14)
    assert result["tied_plurality_coverage"] == 1.0
    assert result["plurality_confusion"][0][1] == 2
    assert result["disagreement"]["n"] == 1
    assert result["consensus"]["n"] == 12
    assert result["expressed_confusion"][6][6] == 2


def test_log_domain_does_not_saturate_at_machine_epsilon():
    logits = np.zeros((14, 7))
    logits[:, 6] = 10000.0
    res = score.metrics(labels(), logits, logits)
    assert res["cross_entropy"] == pytest.approx(10000 * 12 / 14)
    with pytest.raises(ValueError):
        score.metrics(labels(), logits[:, 1:], logits)
    with pytest.raises(ValueError):
        score.metrics(labels(), logits, np.full_like(logits, np.nan))


def test_paired_actor_resampling_uses_all_clips_and_averages_seed_effects():
    group = np.repeat([1, 2], (2, 6))
    examples = np.array([[1, 1, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1]], float)
    out = score.paired(examples, group, draws=400)
    assert out["delta"] == 0.625
    assert out["interval95"] == [0.5, 1.0]
    assert out["clusters"] == 2
    assert out["wins"] == 2
    assert out["seed_delta"] == [0.25, 1.0]
    with pytest.raises(ValueError):
        score.paired(examples, group[:-1], draws=10)


def test_repeated_votes_retained_and_audited():
    files = ["a.wav", "b.wav"]
    rows = [
        {
            "file_name": f,
            "evaluator": str(i % 4),
            "emotion_recognized": "anger" if i < 3 else "joy",
            "audio_quality": "bad" if i == 3 else "good",
        }
        for i in range(5)
        for f in files
    ]
    matrix, audit = score.votes(files, rows, 5)
    np.testing.assert_allclose(matrix, np.array([[0.6, 0, 0, 0.4, 0, 0, 0]] * 2))
    assert audit["repeat_evaluator_rows"] == 2
    assert audit["quality"] == {"good": 8, "bad": 2}
    with pytest.raises(ValueError):
        score.votes(files, rows[:-1], 5)
    with pytest.raises(ValueError):
        score.votes(files, rows + [dict(rows[0], file_name="c.wav")], 5)


def test_matched_columns_keep_raw_difference_sign():
    ann = labels()
    high = np.eye(7)[ann.expressed] * 1.5
    zero = np.zeros_like(high)
    result = score.evaluate(
        ann,
        {
            "v5": (zero, zero),
            "guided_medium232_29": (high, high),
            "guided_medium232": (high, high),
            "joint": (high, high),
        },
        "initial",
    )
    diff = result["comparisons"]["guided_medium232_29/v5"]
    assert diff["cross_entropy"]["delta"] < 0
    assert diff["cross_entropy"]["positive_favors"] == "right"
    assert diff["accuracy_expressed"]["delta"] > 0
    assert result["comparisons"]["joint/guided_medium232"]["cross_entropy"][
        "interval95"
    ] == [0.0, 0.0]


def test_seeds_are_aligned_before_subtracting():
    groups = score.groups(["frozen", "refit.all.51701", "refit.all.32677"])
    assert groups["refit.all"] == ["refit.all.32677", "refit.all.51701"]
    assert groups["frozen"] == ["frozen"]
    with pytest.raises(ValueError):
        score.groups(["arm.invalid"])
