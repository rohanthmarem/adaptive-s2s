import json
import sys
from fractions import Fraction
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from benchmark_reasoning_roles import EXPERIMENT, metadata, structural, support
from train_reasoning_roles import (
    CALIBRATE,
    DESTINATION,
    DIAGNOSTIC,
    REPORT,
    TRAIN,
    Model,
    annotated,
    calibrate,
    digest,
    templates,
    verified_rows,
)


def test_role_training_and_evaluation_are_separate():
    documents = [templates(x) for x in (TRAIN, DIAGNOSTIC, CALIBRATE)]
    prompts = [t.lower() for document in documents for _, _, t in document]
    assert len(set(prompts)) == len(prompts)
    for path in (TRAIN, CALIBRATE):
        assert all(
            len(r.roles) < 4 and len(set(r.roles)) == len(r.roles)
            for r in annotated(path, 1)
            if not r.control
        )
    holds = structural()
    assert len(holds["new_surfaces"]) == 48 and len(holds["new_programs"]) == 44
    assert len(holds["controls"]) == 30
    for split in ("new_surfaces", "new_programs"):
        rows = holds[split]
        for first, second in zip(rows[::2], rows[1::2], strict=True):
            assert first[0] == second[0] and first[1] != second[1]
            assert {first[2], second[2]} == {"yes", "no"}


def test_thresholds_reproduce_from_frozen_operands():
    model = Model.load(DESTINATION)
    report = json.loads(REPORT.read_text())
    assert digest(DESTINATION) == metadata()["model"]
    assert digest(CALIBRATE) == report["calibration"]["sha256"]
    rows = list(annotated(CALIBRATE))
    thresholds, rule = calibrate(rows, model)
    assert thresholds == model.threshold and json.loads(json.dumps(rule)) == report["threshold_selection"]
    assert verified_rows(rows, model) == report["calibration"]["verified"]


@pytest.mark.parametrize(
    ("phrase", "expected"),
    [
        ("Yes, that's 300 cents.", Fraction(3)),
        ("No, the gap is 1 hour.", Fraction(60)),
        ("No, that's 8.25 dollars.", Fraction(33, 4)),
        ("Yes, that's 14 books.", Fraction(14)),
        ("Yes.", None),
        ("Yes, 3 hours or 5 hours.", None),
    ],
)
def test_holdouts_score_the_amount_separately(phrase, expected):
    assert support(phrase) == expected


def test_role_model_and_older_reports_keep_their_original_hashes():
    report = json.loads((EXPERIMENT / "role_external.json").read_text())
    old = json.loads((EXPERIMENT / "external_v3.json").read_text())
    assert old["splits"].keys() <= report["splits"].keys()
    for name, record in old["splits"].items():
        split = report["splits"][name]
        assert record["sha256"] == split["sha256"]
        assert record["arms"]["combined"] == split["arms"]["combined"]
