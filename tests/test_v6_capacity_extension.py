import copy
import json

import numpy as np
import pytest

from scripts import v6_capacity_extension as study


@pytest.mark.parametrize(
    "kind,first,second",
    [
        ("distill", "guided_medium232", "resume_medium232"),
        ("prune", "prune_medium232", "prefix_medium232"),
    ],
)
def test_control_and_budget_are_prespecified(kind, first, second):
    _, primary, control = study.design(kind)
    assert (primary.name, control.name) == (first, second)
    assert (primary.shape, primary.frozen) == (control.shape, control.frozen)
    assert primary.source != control.source


def test_reject_teacher_change_and_artifact_substitution(tmp_path):
    spec = json.loads(study.PRUNE.read_bytes())
    report = json.loads(study.REPORT.read_bytes())
    _, greedy, prefix = study.design("prune")
    study.check_pruning(spec, report, greedy, report["exports"][greedy.source]["sha"])
    with pytest.raises(ValueError):
        study.check_pruning(
            spec, report, greedy, report["exports"][prefix.source]["sha"]
        )
    changed = copy.deepcopy(report)
    changed["routes"]["greedy"] *= 2
    with pytest.raises(ValueError):
        study.check_pruning(
            spec, changed, greedy, report["exports"][greedy.source]["sha"]
        )


def test_held_predictions_and_revised_recipes_cannot_enter_paired_development():
    left = ({"x": 0.8}, {"fingerprint": "A", "params": 1}, np.array([0.6, 0.5]))
    right = ({"x": 0.8}, {"fingerprint": "B", "params": 1}, np.array([0.6, 0.4]))
    with pytest.raises(ValueError):
        study.same_training(left, right)
    with pytest.raises(ValueError):
        study.same_training(left, ({"x": 0.9}, left[1], left[2]))
    with pytest.raises(ValueError):
        study.same_training(left, (left[0], left[1] | {"params": 10000001}, left[2]))
