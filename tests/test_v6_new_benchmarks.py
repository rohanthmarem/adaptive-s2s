import json
from copy import deepcopy
from pathlib import Path

import pytest

from scripts import v6_new_benchmarks as b


def load(name):
    return json.loads(Path("experiments", name).read_bytes())


def test_bilingual_panels_keep_repeated_answers_and_all_class_scores_apart():
    result = load("encoder_v6/humdial_test.json")
    scores, conflicts, checks = b.humdial(result)
    assert scores["baseline"] == "mixed.matched"
    assert [s["id"] for s in scores["rows"]] == list(b.MODELS)
    original = result["listener"]["summary"]["mixed.grown"]
    assert scores["rows"][0]["values"] == [original[key]["seven"] for key in ("all", "en", "zh")]
    assert conflicts["rows"][0]["values"] == [
        original[key]["four"] for key in ("conflict", "agreement", "all")
    ]
    assert checks["rows"][-1]["values"][1] == 1
    assert len(scores["rows"]) == len(conflicts["rows"]) == 10
    assert (
        scores["rows"][0]["paired"][0]
        == result["contrasts"]["all"]["mixed.grown-mixed.matched"]["seven"]["interval"]
    )
    assert (
        scores["rows"][0]["paired"][2]
        == result["contrasts"]["zh"]["mixed.grown-mixed.matched"]["seven"]["interval"]
    )


@pytest.mark.parametrize(
    "path,bad",
    [
        (("listener", "summary", "v5", "all", "n"), 199),
        (("listener", "summary", "mixed.matched", "all", "four"), 0.78),
        (("choice_audit_in_sample", "agreement", "repeated"), 84),
        (("choice_audit_in_sample", "conflict", "repeated_gold"), 27),
        (("listener", "summary", "mixed.grown", "en", "seven"), 1.12),
        (("listener", "summary", "mixed.grown", "all", "seeds", "four"), [0, 0]),
        (("contrasts", "agreement", "mixed.grown-mixed.matched", "four", "mean"), 0.155),
        (("contrasts", "all", "mixed.grown-mixed.matched", "seven", "interval"), [0.3, 0.2]),
    ],
)
def test_bilingual_panel_rejects_mixed_scoring_rules(path, bad):
    record = load("encoder_v6/humdial_test.json")
    obj = record
    for k in path[:-1]:
        obj = obj[k]
    obj[path[-1]] = bad
    with pytest.raises(ValueError):
        b.humdial(record)


def test_fourier_report_reconciles_all_three_comparisons():
    result = load("synthesis/fourier/primary.json")
    means, tails = b.fourier(result)
    assert means["baseline"] == "accelerate"
    assert means["rows"][0]["values"] == pytest.approx([167.3384, 232.4592, 365.4867, 723.5426])
    assert means["rows"][-1]["values"] == pytest.approx([204.1964, 283.3865, 418.9234, 785.7107])
    assert (
        tails["rows"][0]["values"][1]
        == result["candidate"]["whole"]["timings"]["full_ms"]["trial_p95"]
    )
    assert all("90" in r["detail"] and "30" in r["detail"] for r in tails["rows"])
    for changed in ("ratio", "reference_mean", "trial_mean", "pairs", "trial_p95"):
        altered = deepcopy(result)
        altered["candidate"]["fused"]["timings"]["first_ms"][changed] *= 2
        with pytest.raises(ValueError):
            b.fourier(altered)
    for k in ("held_access", "promotion"):
        with pytest.raises(ValueError):
            b.fourier(result | {k: True})
