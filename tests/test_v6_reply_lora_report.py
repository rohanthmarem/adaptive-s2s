from copy import deepcopy

import numpy as np
import pytest

from scripts import run_v6_reply_lora as runner
from scripts import v6_reply_lora_report as report


@pytest.mark.parametrize("study", ["small", "large"])
def test_layer_verification_checks_every_index_and_projection(study):
    cfg = runner.STUDIES[study]
    order = (["linear_attention"] * 3 + ["full_attention"]) * cfg["full"]
    targets = runner.PLAN["train"]["targets"]
    paths = [f"{i}.{key}" for i, k in enumerate(order) for key in targets[k]]
    smoke = {
        "arm": "paired",
        "gradient_paths": 4 * len(order),
        "initial": 3,
        "final": 0.3,
        "exact_disable": True,
    }
    arm = {"targets": paths, "parameters": 100, "projection": 40}
    record = {
        "layout": order,
        "wiring": smoke,
        "arms": {k: deepcopy(arm) for k in runner.PLAN["arms"]},
    }
    assert report.projections(study, record) == paths
    for key, value in (("gradient_paths", len(paths) - 1), ("exact_disable", False), ("final", 3)):
        bad = deepcopy(record)
        bad["wiring"][key] = value
        with pytest.raises(ValueError):
            report.projections(study, bad)
    bad = deepcopy(record)
    bad["arms"]["timing"]["targets"][1] = paths[0]
    with pytest.raises(ValueError):
        report.projections(study, bad)
    bad = deepcopy(record)
    bad["layout"][:4] = reversed(bad["layout"][:4])
    with pytest.raises(ValueError):
        report.projections(study, bad)


def test_only_promote_wins_across_scripts_without_truncation():
    result = {"script": {k: {"both": 0} for k in range(3)}, "unique": {"at_limit": 1}}
    summary = {key: deepcopy(result) for key in ("paired", "base_paired", "shuffled")}
    comparison = {
        "primary": {"both": {"delta": 0.05, "interval": [0.001, 0.11]}, "free": {"delta": 0.02}}
    }
    effects = {key: deepcopy(comparison) for key in ("base_paired", "shuffled", "timing")}
    summary["paired"]["script"][0]["both"] = 5
    assert not report.gate(summary, effects)["passed"]
    summary["paired"]["script"][2]["both"] = 1
    assert report.gate(summary, effects)["passed"]
    for key in effects:
        bad = deepcopy(effects)
        bad[key]["primary"]["both"]["interval"][0] = 0
        assert not report.gate(summary, bad)["passed"]
        if key != "timing":
            for metric, value in (("both", 0.049), ("free", 0.0)):
                bad = deepcopy(effects)
                bad[key]["primary"][metric]["delta"] = value
                assert not report.gate(summary, bad)["passed"]
    summary["paired"]["unique"]["at_limit"] = 2
    assert not report.gate(summary, effects)["passed"]


def test_extract_residual_baseline_matched_to_each_tuned_model(monkeypatch, tmp_path):
    names = [
        "text",
        "plain_tuned_shuffle",
        "plain_tuned_timing",
        "paired",
        "timing",
        "constant",
        "shuffled",
        "disabled",
    ]
    outputs = {name + ".npz": index for index, name in enumerate(names)}
    monkeypatch.setattr(report.audio, "load", lambda path, sha: {"logp": np.array([sha])})
    monkeypatch.setattr(report, "translations", lambda *_: ([], [0]))
    monkeypatch.setattr(
        report.metrics,
        "grade",
        lambda panel, texts, y, b, counts, levels: {"unique": {}, "diff": (y - b).item()},
    )
    for key, reference in zip(names, [0, 1, 2, 0, 2, 0, 1, -1], strict=True):
        item = report.grade(
            tmp_path, {"outputs": outputs}, key, np.array([-1]), None, b"", None, None, None
        )
        assert item["diff"] == names.index(key) - reference
