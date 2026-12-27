import numpy as np
import pytest

from scripts import v6_transfer_score as report


def held():
    labels = [4, 0, 1, 1, 2, 4, 4, 4]
    names = ["a", "a", "b", "b", "b", "x", "x", "y"]
    return [
        {
            "id": str(i),
            "speaker": name,
            "split": "test",
            "corpus": "cremad" if i < 5 else "ravdess",
            "label_idx": k,
            "soft_target": np.eye(8)[k],
        }
        for i, (k, name) in enumerate(zip(labels, names, strict=True))
    ]


def logs(rows):
    p = np.zeros((len(rows), 8))
    for i, row in enumerate(rows):
        p[i, row["label_idx"]] = 5
    return p


def test_no_corpus_mask_on_listener_and_excess_predictions():
    rows = held()
    x = logs(rows)
    x[0, 7] = 8
    score = report.speaker_metrics(rows, x)
    assert score["acted"]["mean"] == 1
    assert score["unrestricted"]["mean"] == pytest.approx(0.9)
    assert score["listener"]["mean"] == 0.8
    assert score["neutral_fp"]["mean"] == 1
    assert score["listener"]["n"] == 5
    assert score["neutral_fp"]["n"] == 1
    assert score["acted"]["lo"] == 1
    assert score["neutral_fp"]["valid"] < 10_000
    assert np.isfinite(score["listener_ce"]["mean"])


def test_actor_resampling_and_right_minus_left():
    rows = held()
    x = logs(rows)
    y = x.copy()
    y[2:5] = np.roll(y[2:5], 1, axis=1)
    cmp = report.speaker_metrics(rows, x, baseline=y)
    assert cmp["acted"]["mean"] == pytest.approx(0.3)
    assert cmp["acted"]["lo"] == 0
    assert cmp["acted"]["hi"] == 0.5
    assert cmp["listener"]["mean"] == pytest.approx(0.6)
    assert cmp["neutral_fp"]["mean"] == 0
    assert cmp["acted"]["valid"] == 10000
    assert cmp == report.speaker_metrics(rows, x, baseline=y)
    assert all(
        k["mean"] == 0 for k in report.speaker_metrics(rows, y, baseline=y).values()
    )


def test_reject_unmatched_splits_and_broken_labels():
    rows = held()
    with pytest.raises(ValueError):
        report.speaker_metrics(rows, logs(rows)[:-1])
    with pytest.raises(ValueError):
        report.speaker_metrics(rows, logs(rows) * np.nan)
    with pytest.raises(ValueError):
        report.speaker_metrics(rows, logs(rows), baseline=logs(rows)[:-1])
    for patch in (
        {"split": "train"},
        {"id": "1"},
        {"label_idx": 7},
        {"soft_target": np.zeros(8)},
    ):
        bad = [rows[0] | patch, *rows[1:]]
        with pytest.raises(ValueError):
            report.speaker_metrics(bad, logs(bad))


def test_bundle_requires_pinned_development_lock_before_test(tmp_path):
    with pytest.raises(ValueError, match="lock"):
        report.pinned("joint", tmp_path, tmp_path)
