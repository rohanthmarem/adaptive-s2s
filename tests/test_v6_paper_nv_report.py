import numpy as np
import pytest

from scripts.v6_paper_nv_report import check_fold, summarize


def test_scores_are_matched_to_exact_held_examples():
    target = np.array([0, 0, 1, 1])
    fold = {
        "ids": [0, 3],
        "pred": [0, 0],
        "WA": 0.5,
        "UA": 0.5,
        "WF1": 1 / 3,
        "validation_WA": 1.0,
        "best_epoch": 2,
    }
    check_fold(fold, target, np.array([0, 3]), 100)
    for error in ({"ids": [1, 3]}, {"pred": [0, 1]}, {"best_epoch": 101}, {"WF1": 0.5}):
        with pytest.raises(ValueError):
            check_fold(fold | error, target, np.array([0, 3]), 100)


def test_paired_intervals_average_repeats_before_resampling_people():
    people = np.repeat(np.arange(24), 60)
    hits = {k: np.zeros((5, len(people)), dtype=bool) for k in ["reference", "new"]}
    hits["new"][0] = True
    hits["new"][1:, people < 12] = True
    reports = {
        k: [{"WA": float(v), "UA": 0.0, "WF1": 0.0} for v in a.mean(1)]
        for k, a in hits.items()
    }

    def paired(grid, actors):
        assert len(actors) == grid.shape[0] == 1440
        return [{"delta_reference_wa": float((v - grid[:, 0]).mean())} for v in grid.T]

    res = summarize(hits, reports, people, paired, ["reference"])
    assert res["models"]["new"]["WA"] == pytest.approx(0.6)
    assert res["comparisons"]["reference"]["all"]["new"][
        "delta_reference_wa"
    ] == pytest.approx(0.6)
    assert res["comparisons"]["reference"]["additional"]["new"][
        "delta_reference_wa"
    ] == pytest.approx(0.5)


def test_prior_supervision_is_counted_once_per_actor():
    from scripts.v6_paper_nv_report import prior_buckets

    actors = np.repeat(np.arange(24), 60)
    folds = np.repeat([*([0, 1, 2, 3] * 4), 4, 4, 4, -1, -1, -1, -1, -1], 60)
    masks = prior_buckets(actors, folds)
    assert {k: int(v.sum()) for k, v in masks.items()} == {
        "trained": 960,
        "calibration": 180,
        "untouched": 300,
    }
    folds[3] = -1
    with pytest.raises(ValueError):
        prior_buckets(actors, folds)
    with pytest.raises(ValueError):
        prior_buckets(actors, np.zeros_like(folds))
