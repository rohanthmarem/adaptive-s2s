import copy

import numpy as np
import pytest

from scripts import v6_transition_study as study
from scripts import v6_zed as zed


def example():
    return {
        arm: {
            "actor_EDER": 0.5,
            "cost": count,
            "ticks": 44,
            "recordings": 2,
            "panel_digest": "a",
            "seed": study.SEEDS,
        }
        for count, arm in enumerate(study.ft.ARMS, 1)
    }


def test_selection_excludes_controls_and_breaks_ties_before_external_evaluation():
    d = example()
    d["v5"]["actor_EDER"] = 0.0
    assert study.choose(d) == "guided_medium232"
    d["grow18"]["actor_EDER"] = 0.49
    assert study.choose(d) == "grow18"
    for key, value in [
        ("ticks", 45),
        ("panel_digest", "b"),
        ("seed", [99]),
        ("actor_EDER", float("nan")),
    ]:
        altered = copy.deepcopy(d)
        altered["unit232"][key] = value
        with pytest.raises(ValueError):
            study.choose(altered)
    d.pop("elapsed")
    with pytest.raises(ValueError):
        study.choose(d)


def test_criteria_use_all_utterances_within_each_actor_and_corpus():
    y = zed.reference(0.32, "happy", 0.08, 0.24)
    p = np.eye(4)[[0, 2, 2, 0]]
    panel = [
        {"corpus": source, "speaker": speaker}
        for source, speaker in zip("aaab", "1123", strict=True)
    ]
    report = study.describe(panel, [y] * 4, [p, np.roll(p, 2, axis=0), p, p])
    assert report["actor_EDER"] == pytest.approx(0.125)
    assert report["ticks"] == 16 and report["recordings"] == 4
    with pytest.raises(ValueError):
        study.describe(panel, [y] * 3, [p] * 4)


def test_same_recording_control_preserves_posteriors_and_moves_time():
    p = [np.eye(4)[[0, 0, 0, 2, 3]], np.eye(4)[[2, 2, 0]]]
    shifted = study.rotate(p)
    assert [a.argmax(1).tolist() for a in shifted] == [[2, 3, 0, 0, 0], [0, 2, 2]]
    assert p[0].argmax(1).tolist() == [0, 0, 0, 2, 3]
    base = study.constant([5, 3], 2)
    assert [a[:, 2].sum() for a in base] == [5, 3]


def test_frozen_training_prior_uses_seconds_not_label_counts():
    y = [np.eye(4)[[1, 2]] * [[0.08], [0.005]], np.eye(4)[[2]] * 0.01]
    assert study.global_class(y) == 1


def test_perfect_predictions_remain_in_range_for_float32_time_intervals():
    y = np.tile(np.array([0.0, 0.08, 0.0, 0.0], dtype=np.float32), (28, 1))
    report = study.describe(
        [{"corpus": "sample", "speaker": "A"}], [y], [np.tile([0, 1, 0, 0], (28, 1))]
    )
    assert report["actor_EDER"] == pytest.approx(0)
