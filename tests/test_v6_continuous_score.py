import copy
import json

import numpy as np
import pytest

from scripts.v6_continuous_score import (
    compare,
    record_summary,
    segment_max,
    validate_freeze,
    validation_only,
)
from scripts.v6_continuous_train import ARMS, TRAIN


def test_annotated_span_maximum_on_delayed_and_already_available_scores():
    p = np.zeros((5, 2))
    p[0] = p[1] = 1
    p[2] = [0.5, 0.4]
    p[3] = [0.8, 0.1]
    p[4] = [0.2, 0.9]
    np.testing.assert_equal(segment_max(p, 0, 2, 2), [0.8, 0.4])
    np.testing.assert_equal(segment_max(p, 0, 2, 2, wall=True), [0, 0])
    np.testing.assert_equal(segment_max(p, 0, 3, 2, wall=True), [0.5, 0.4])
    np.testing.assert_equal(segment_max(p, 2, 5, 2), [0.2, 0.9])
    np.testing.assert_equal(segment_max(p, 2, 5, 0), [0.8, 0.9])


def test_grouped_paired_scores_do_not_collapse_into_pooled_scores():
    y = np.array([[0, 0], [1, 1], [1, 1]])
    correct = [("r1", y, y), ("r2", y, y)]
    baseline = [("r2", y, 1 - y), ("r1", y, y)]
    new = record_summary(correct, [0.5, 0.5], 2)
    old = record_summary(baseline, [0.5, 0.5], 2)
    report = compare(new, old)
    assert report["macro"]["groups"] == 2
    assert report["macro"]["wins"] == 1
    assert report["macro"]["delta"] == pytest.approx(1 / 6)
    assert new["events"]["laugh"]["aligned"]["2"]["f1"] == 1.0
    assert new["events"]["filled_pause"]["delivered"]["1"]["f1"] == 0.0
    old["by_team"]["unseen"] = old["by_team"].pop("r1")
    with pytest.raises(ValueError, match="groups"):
        compare(new, old)


def test_lock_cannot_be_used_to_inspect_test_labels_during_selection():
    for s in ["test", "sbc"]:
        with pytest.raises(ValueError):
            validation_only(s)


def test_unmatched_or_partial_arms_cannot_be_frozen(tmp_path):
    from scripts import v6_continuous_train as train
    from scripts.v6_continuous_train import MODELS, PLAN_PATH, digest

    record = {
        "dev": "dev_inputs",
        "plan": digest(PLAN_PATH),
        "by_team": {str(i): [0.25, 0.75] for i in range(5)},
        "script": digest(train.Path(train.__file__)),
        "selection": digest(
            train.Path(train.__file__).with_name("v6_continuous_metrics.py")
        ),
        "thresholds": [0.2, 0.2],
    }
    source = {}
    for name in ARMS:
        path = tmp_path / f"{name}.pt"
        path.write_bytes(name.encode())
        data = copy.deepcopy(record)
        data.update(
            arm=name,
            model=MODELS[name.split("_")[0]]["sha"],
            sha=digest(path),
            lag=0 if name == "v5_native" else 2,
        )
        if name != "v5_native":
            data.update(
                train="training", selected_epoch=1, scores=[0.5] * TRAIN["epochs"]
            )
        source[name] = data
    validate_freeze(source, tmp_path)
    bad = json.loads(json.dumps(source))
    bad["small_linear"]["train"] = "another population"
    with pytest.raises(ValueError):
        validate_freeze(bad, tmp_path)
    with pytest.raises(ValueError):
        validate_freeze({"v5_native": source["v5_native"]}, tmp_path)
    path.write_bytes(b"altered")
    with pytest.raises(ValueError):
        validate_freeze(source, tmp_path)
