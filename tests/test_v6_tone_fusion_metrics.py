import json
from copy import deepcopy

import numpy as np
import pytest

from scripts import v6_tone_attention_metrics as frozen
from scripts import v6_tone_fusion_metrics as fusion


ARMS = ("fusion", "shifted", "p40")
CONTROLS = ("p40", "shifted")


def inputs():
    targets = np.full((73, 4, 192), -1, dtype=np.int64)
    targets[:, :, :32] = np.arange(4)[None, :, None]
    targets[:, :, 32] = 248046
    generated = {name: targets.copy() for name in ARMS}
    generated["p40"][15:] = targets[15:, :1]
    generated["shifted"] = targets[:, [1, 2, 3, 0]]
    scores = np.zeros((73, 4, 4, 192), dtype=np.float32)
    scores[..., :33] = -2
    diagonal = np.arange(4)
    scores[:, diagonal, diagonal, 32] = -1
    token_logp = {name: scores.copy() for name in ARMS}
    token_logp["shifted"][:, diagonal, diagonal, 0] = -3
    token_logp["p40"][15:, diagonal, diagonal, 0] = -3
    return {
        "token_logp": token_logp,
        "generated": generated,
        "targets": targets,
        "components": np.maximum(0, np.arange(73, dtype=np.int64) - 14),
        "stops": [248046, 248044],
        "decode": lambda ids: "".join(chr(97 + i % 24) for i in ids),
        "labels": ["neutral", "happy", "sad", "angry"],
    }


@pytest.fixture(scope="module")
def report():
    data = inputs()
    for panel in ("token_logp", "generated"):
        for values in data[panel].values():
            values.flags.writeable = False
    data["targets"].flags.writeable = False
    return fusion.evaluate(*data.values())


def test_registered_labels_terminal_denominators_and_cluster_intervals(report):
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert report["promote"] is False
    assert report["gate"]["passed"] is True
    assert all(report["gate"]["checks"].values())
    metrics = report["metrics"]
    assert metrics["focus"] == "fusion"
    assert metrics["primary"] == "likelihood.both"
    assert metrics["estimand"] == "likelihood.both_mean_per_reply_including_terminal"
    assert metrics["primary_available"] is True
    assert metrics["labels"] == ["neutral", "happy", "sad", "angry"]
    assert (metrics["skip"], metrics["width"], metrics["margin"]) == (8, 24, 1e-6)
    assert (metrics["queries"], metrics["components"], metrics["pairs"], metrics["rows"]) == (
        73, 59, 438, 292
    )
    assert (metrics["draws"], metrics["seed"]) == (10000, 291780)
    assert metrics["denominators"]["off_diagonal"] == 876
    assert metrics["denominators"]["trigram_repetition"]["fusion"] == 292 * 30
    assert metrics["likelihood"]["arms"]["fusion"]["diagonal"] == pytest.approx(-2 + 1 / 33)
    assert metrics["likelihood"]["arms"]["fusion"]["off_diagonal"] == -2
    assert metrics["likelihood"]["arms"]["fusion"]["top1_count"] == 292
    draws = np.random.default_rng(291780).integers(59, size=(10000, 59))
    large = (draws == 0).sum(axis=1)
    small = 59 - large
    low, high = np.quantile(small / (15 * large + small), [0.025, 0.975])
    for domain in ("window", "overlap", "likelihood"):
        panel = metrics[domain]
        assert tuple(panel["arms"]) == ARMS
        assert tuple(panel["paired"]) == CONTROLS
        assert panel["arms"]["fusion"]["both_count"] == 438
        assert panel["arms"]["p40"]["both_count"] == 90
        assert panel["arms"]["shifted"]["both_count"] == 0
        pair = panel["paired"]["p40"]["both"]
        assert pair == {
            "total": 438, "fusion_count": 438, "control_count": 90,
            "fusion_only": 348, "control_only": 0, "both_correct": 90, "neither_correct": 0,
            "net_wins": 348, "delta": 348 / 438, "low": pytest.approx(low),
            "high": pytest.approx(high),
        }
        assert panel["paired"]["shifted"]["both"]["low"] == 1
    assert tuple(report["diagnostics"]["arms"]) == ARMS
    assert tuple(report["diagnostics"]["paired"]) == CONTROLS
    assert report["diagnostics"]["paired"]["p40"]["lexical_stop"]["total"] == 292


def test_retained_arms_and_every_interval_match_alternative_frozen_slots(report):
    data = inputs()
    slots = {"fusion": "context", "p40": "final_only", "shifted": "readout"}
    for name in ("generated", "token_logp"):
        values = data[name]
        data[name] = {
            "context": values["fusion"],
            "readout": values["shifted"],
            "final_only": values["p40"],
            "shared": values["shifted"],
            "shuffled": values["fusion"],
            "zero": np.repeat(values["fusion"][:, :1], 4, axis=1),
        }
    reference = frozen.evaluate(**data)
    for domain in ("window", "overlap", "likelihood", "diagnostics"):
        source = reference if domain == "diagnostics" else reference["metrics"]
        actual = report if domain == "diagnostics" else report["metrics"]
        for name, slot in slots.items():
            assert actual[domain]["arms"][name] == source[domain]["arms"][slot]
        for name in CONTROLS:
            expected = source[domain]["paired"][slots[name]]
            retained = actual[domain]["paired"][name]
            assert retained.keys() == expected.keys()
            for key, items in expected.items():
                for field, value in items.items():
                    assert retained[key][field.replace("context_", "fusion_")] == value


def test_ineligible_pairs_stay_in_denominator_both_stops_at_cap_and_incomplete_rows():
    data = inputs()
    data["generated"]["p40"][:] = data["targets"]
    rows = data["generated"]["fusion"]
    rows[0, 0, 31:33] = [248046, -1]
    rows[1, 0, :] = 0
    rows[2, 0, 0] = 248045
    rows[3, 0, 32] = -1
    rows[4, 0, :-1] = 0
    rows[4, 0, -1] = 248044
    result = fusion.evaluate(**data)
    row = result["metrics"]["window"]["arms"]["fusion"]
    assert row == {
        "eligible_pairs": 426, "ineligible_pairs": 12, "both_count": 426, "both": 426 / 438
    }
    diag = result["diagnostics"]["arms"]["fusion"]
    assert diag["capped_count"] == diag["incomplete_count"] == diag["special_count"] == 1
    assert diag["lexical_stop_count"] == 289
    assert diag["stop_at_cap_count"] == 1
    assert result["metrics"]["likelihood"]["arms"]["fusion"]["both_count"] == 438
    pair = result["metrics"]["window"]["paired"]["p40"]["both"]
    assert pair["control_only"] == 12 and pair["net_wins"] == -12
    assert result["gate"]["passed"] is False


def test_gate_boundaries_use_p40_point_estimates_and_both_strict_lower_bounds(report):
    metrics, diagnostics = deepcopy((report["metrics"], report["diagnostics"]))
    teacher = metrics["likelihood"]["paired"]
    teacher["p40"]["both"]["net_wins"] = 22
    window = metrics["window"]["paired"]["p40"]["both"]
    window.update(net_wins=0, delta=0, low=-0.2)
    lexical = diagnostics["paired"]["p40"]["lexical_stop"]
    lexical.update(net_wins=-14, delta=-14 / 292, low=-0.4)
    arms = diagnostics["arms"]
    arms["fusion"].update(repeated_trigrams=4, trigrams=20)
    arms["p40"].update(repeated_trigrams=3, trigrams=20)
    assert fusion._gate(metrics, diagnostics)["passed"]
    for item, key, value in (
        (teacher["p40"]["both"], "net_wins", 21),
        (teacher["p40"]["both"], "low", 0),
        (teacher["shifted"]["both"], "low", 0),
        (window, "net_wins", -1),
        (lexical, "net_wins", -15),
        (arms["fusion"], "repeated_trigrams", 5),
    ):
        original = item[key]
        item[key] = value
        gate = fusion._gate(metrics, diagnostics)
        assert gate["passed"] is False
        assert list(gate["checks"].values()).count(False) == 1
        item[key] = original


def test_missing_teacher_panel_cannot_pass_or_remove_window_denominator():
    data = inputs()
    data["targets"][0, 1] = data["targets"][0, 0]
    result = fusion.evaluate(**data)
    assert result["metrics"]["primary_available"] is False
    assert result["metrics"]["likelihood"] is result["metrics"]["overlap"] is None
    assert result["metrics"]["window"]["paired"]["p40"]["both"]["total"] == 438
    assert result["gate"]["passed"] is False
    assert result["promote"] is False
    json.dumps(result, allow_nan=False)


def test_wrong_arm_set_labels_dimensions_and_padding_fail_before_grading():
    data = inputs()
    for key in ("token_logp", "generated"):
        panel = data[key]
        for bad in (
            {name: panel[name] for name in ("fusion", "p40")},
            panel | {"context": panel["fusion"]},
            panel | {"p40": np.array(0)},
            panel | {"shifted": np.ma.array(panel["shifted"])},
        ):
            with pytest.raises(ValueError):
                fusion.evaluate(**(data | {key: bad}))
    for change in (
        {"components": np.arange(73)},
        {"stops": data["stops"][::-1]},
        {"labels": data["labels"][::-1]},
    ):
        with pytest.raises(ValueError):
            fusion.evaluate(**(data | change))
    data["token_logp"]["shifted"][2, 3, 1, 45] = -1
    with pytest.raises(ValueError):
        fusion.evaluate(**data)
