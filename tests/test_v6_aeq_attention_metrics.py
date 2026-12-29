import json

import numpy as np
import pytest

from scripts import v6_aeq_attention_metrics as metrics


def _voices(triples):
    rows = (
        [[0, 0, 0]] * triples
        + [[0, 0, 1]] * (49 - triples)
        + [[0, 1, 0]] * (27 - triples)
        + [[0, 1, 1]] * (31 - triples)
        + [[0, 1, 2]] * (2 + 2 * triples)
    )
    return (np.asarray(rows, dtype=np.int64) + np.arange(109)[:, None]) % 4


def _inputs(triples=0):
    def repeat(values):
        return np.tile(np.asarray(values, dtype=np.int64), (109, 1))

    codes = {
        "gated": repeat([0, 1, 3]),
        "wide": repeat([0, 1, 2]),
        "small": repeat([0, 0, 0]),
    }
    targets = np.zeros((109, 4, 3), dtype=np.float64)
    targets[:, [0, 1, 3], np.arange(3)] = 1
    tables = {
        "context": targets,
        "shared": np.zeros_like(targets),
        "shuffled": targets[:, [1, 3, 2, 0]],
        "readout": targets[:, [1, 1, 2, 3]],
        "zero": targets[:, [0, 0, 0, 0]],
    }
    return {
        "codes": codes,
        "likelihood": {k: x - 2 for k, x in tables.items()},
        "overlap": {k: 100 * x for k, x in tables.items()},
        "suffix": {k: 50 * x for k, x in tables.items()},
        "stopped": {k: np.ones((109, 4), dtype=bool) for k in tables},
        "speakers": _voices(triples),
        "rates": np.full((109, 3), 16000, dtype=np.int64),
        "suffix_valid": {k: np.ones_like(x, dtype=bool) for k, x in tables.items()},
        "suffix_reference_valid": np.ones((109, 3), dtype=bool),
    }


def test_frozen_listener_and_model_crosses_use_the_correct_axes():
    inputs = _inputs()
    for value in inputs.values():
        arrays = value.values() if isinstance(value, dict) else [value]
        for array in arrays:
            array.flags.writeable = False
    result = metrics.evaluate(**inputs)
    json.dumps(result, allow_nan=False)
    plan = result["design"]
    assert plan["primary_population"] == "all" and plan["primary"] == "likelihood_both"
    assert plan["primary_pairs"] == 327
    assert plan["routed_columns"] == ["neutral", "happy", "sad", "angry"]
    assert plan["delivery"] == ["neutral", "amused", "anger"]
    assert plan["oracle_codes"] == [0, 1, 3] and plan["happy_is_proxy_for_amused"]
    assert plan["bootstrap"]["conditional_on_observed_voices"]
    assert not (plan["selection"] or plan["promote"] or plan["listener_ratings"])
    assert result["routing"]["gated"]["model"] == result["routing"]["wide"]["model"] == "context"
    assert result["routing"]["small"]["identical_code_pairs"] == 327
    assert not any(result["shared_scripts_differing_by_code"].values())
    expected = {
        "gated": 327, "wide": 109, "small": 0, "readout": 109, "shuffled": 0,
        "oracle": 327, "rotate_left": 0, "rotate_right": 0, "shared": 0, "zero": 0,
    }
    table = result["populations"]["all"]
    assert (table["pairs"], table["scripts"], table["voices"]) == (327, 109, 4)
    assert set(table["arms"]) == set(expected)
    assert set(table["paired"]) == set(expected) - {"gated"}
    for arm, good in expected.items():
        for metric in ("likelihood_both", "overlap_both", "suffix_both"):
            row = table["arms"][arm][metric]
            assert (row["successes"], row["total"]) == (good, 327)
            assert row["low"] == row["rate"] == row["high"] == good / 327
            if arm != "gated":
                diff = table["paired"][arm][metric]
                assert diff["gated_only"] == 327 - good and diff["both_correct"] == good
                assert diff["control_only"] == diff["neither_correct"] == 0
                assert diff["low"] == diff["delta"] == diff["high"] == (327 - good) / 327
    same = result["populations"]["same"]
    assert (same["pairs"], same["scripts"]) == (107, 107)
    assert [row["pairs"] for row in same["by_pair"].values()] == [49, 27, 31]
    assert same["arms"]["wide"]["likelihood_both"]["successes"] == 49
    assert same["arms"]["readout"]["likelihood_both"]["successes"] == 31


def test_derangements_rotate_gated_deliveries_within_script_and_keep_collisions():
    inputs = _inputs()
    codes = inputs["codes"]["gated"]
    codes[:45] = [1, 3, 0]
    codes[45:108] = [3, 0, 1]
    codes[108] = [2, 2, 2]
    result = metrics.evaluate(**inputs)
    table = result["populations"]["all"]
    for name, hits in (("rotate_left", 189), ("rotate_right", 135)):
        assert table["arms"][name]["likelihood_both"]["successes"] == hits
        assert table["paired"][name]["likelihood_both"]["delta"] == -hits / 327
        assert result["routing"][name]["changed_codes_vs_gated"] == 324
        assert result["routing"][name]["identical_code_pairs"] == 3
    assert table["paired"]["oracle"]["likelihood_both"]["delta"] == -1
    assert table["arms"]["gated"]["likelihood_both"]["successes"] == 0


def test_natural_stops_and_suffix_eligibility_cannot_change_teacher_denominator():
    inputs = _inputs()
    logp = inputs["likelihood"]["context"]
    logp[0, 0] = [0, -1e-6, -1]
    logp[1, 0] = [0, -np.nextafter(1e-6, 1), -1]
    inputs["overlap"]["context"][1, 0] = [1e-6, 0, 0]
    inputs["stopped"]["context"][2, 0] = False
    inputs["suffix_reference_valid"][3, 2] = False
    inputs["suffix_valid"]["context"][4, 1, 0] = False
    result = metrics.evaluate(**inputs)
    table = result["populations"]["all"]
    assert table["both_reference_pairs"] == 325
    assert table["scripts_with_reference_pair"] == 109
    assert table["all_three_references"] == 108
    assert [x["both_reference_pairs"] for x in table["by_pair"].values()] == [109, 108, 108]
    assert result["routing"]["gated"]["stopped"] == 326
    focus = table["arms"]["gated"]
    for key, good in (
        ("likelihood_both", 326), ("overlap_both", 323), ("suffix_both", 322),
        ("natural_stop_both", 325), ("suffix_eligible", 322),
    ):
        assert focus[key]["total"] == 327 and focus[key]["successes"] == good
        assert focus[key]["rate"] == good / 327
    assert table["arms"]["small"]["natural_stop_both"]["successes"] == 324


def test_reference_coverage_is_independent_of_the_generated_suffixes():
    inputs = _inputs()
    for cells in inputs["suffix_valid"].values():
        cells.fill(False)
    for have_refs in (True, False):
        inputs["suffix_reference_valid"][:, 1:] = have_refs
        result = metrics.evaluate(**inputs)
        table = result["populations"]["all"]
        assert table["both_reference_pairs"] == (327 if have_refs else 0)
        assert table["scripts_with_reference_pair"] == (109 if have_refs else 0)
        assert table["arms"]["gated"]["likelihood_both"]["rate"] == 1
        assert table["arms"]["gated"]["overlap_both"]["rate"] == 1
        for row in table["arms"].values():
            assert row["suffix_both"]["successes"] == row["suffix_eligible"]["successes"] == 0
            assert row["suffix_both"]["total"] == 327
        json.dumps(result, allow_nan=False)


def test_bootstrap_uses_entire_scripts_and_recounts_pairs_in_every_draw():
    inputs = _inputs(triples=27)
    inputs["codes"]["gated"][27:] = 0
    inputs["codes"]["wide"][:27] = 0
    inputs["codes"]["wide"][27:] = [0, 1, 3]
    result = metrics.evaluate(**inputs)
    draws = np.random.default_rng(291960).integers(109, size=(10000, 109))
    same_wins = 3 * (draws < 27).sum(axis=1)
    same_losses = ((draws >= 27) & (draws < 53)).sum(axis=1)
    all_losses = 327 - same_wins
    for name, size, scripts, losses in (
        ("all", 327, 109, all_losses),
        ("same", 107, 53, same_losses),
        ("same_speaker_same_rate", 107, 53, same_losses),
    ):
        table = result["populations"][name]
        assert table["scripts"] == scripts and table["pairs"] == size
        assert table["usable_draws"] == 10000
        for metric in ("likelihood_both", "overlap_both", "suffix_both"):
            paired = table["paired"]["wide"][metric]
            assert (paired["gated_only"], paired["control_only"]) == (81, size - 81)
            assert paired["delta"] == (162 - size) / size
            for numerator, row in (
                (same_wins, table["arms"]["gated"][metric]),
                (same_wins - losses, paired),
            ):
                samples = numerator / (same_wins + losses)
                low, high = np.quantile(samples, [0.025, 0.975], method="linear")
                np.testing.assert_allclose(
                    [row["low"], row["high"]], [low, high], rtol=0, atol=1e-15
                )


def test_sparse_and_absent_rate_matches_have_explicit_support_without_redrawing():
    inputs = _inputs()
    rates = inputs["rates"]
    rates[1:49, 1] = 44100
    rates[49:76, 0] = 44100
    rates[76:107, 2] = 44100
    result = metrics.evaluate(**inputs)
    draw_ids = np.random.default_rng(291960).integers(109, size=(10000, 109))
    tiny = result["populations"]["same_speaker_same_rate"]
    assert (tiny["pairs"], tiny["scripts"], tiny["voices"]) == (1, 1, 1)
    assert tiny["usable_draws"] == int((draw_ids == 0).any(axis=1).sum())
    assert [r["pairs"] for r in tiny["by_pair"].values()] == [1, 0, 0]
    rates[0, 1] = 44100
    empty = metrics.evaluate(**inputs)["populations"]
    assert empty["all"] == result["populations"]["all"]
    assert empty["same"] == result["populations"]["same"]
    subset = empty["same_speaker_same_rate"]
    assert subset["pairs"] == subset["scripts"] == subset["voices"] == subset["usable_draws"] == 0
    assert subset["arms"]["gated"]["likelihood_both"]["rate"] is None
    for key in ("delta", "low", "high"):
        assert subset["paired"]["wide"]["overlap_both"][key] is None
    json.dumps(subset, allow_nan=False)


def test_missing_or_corrupted_panels_fail_before_scoring():
    inputs = _inputs()
    for changes in (
        {"delivery": ("neutral", "anger", "amused")},
        {"labels": ("neutral", "happy", "angry", "sad")},
        {"codes": {**inputs["codes"], "oracle": inputs["codes"]["gated"]}},
        {"codes": {**inputs["codes"], "wide": inputs["codes"]["wide"].astype(np.int32)}},
        {"likelihood": {**inputs["likelihood"], "zero": np.zeros((109, 3, 3))}},
        {"overlap": {**inputs["overlap"], "context": np.zeros((109, 4, 3), np.float32)}},
        {"suffix": {k: v for k, v in inputs["suffix"].items() if k != "shared"}},
        {"stopped": {**inputs["stopped"], "readout": np.zeros((109, 4))}},
        {"speakers": inputs["speakers"] % 3},
        {"speakers": inputs["speakers"][:, [2, 1, 0]]},
        {"rates": inputs["rates"] + 1},
        {"suffix_valid": None},
        {"suffix_reference_valid": None},
        {"suffix_reference_valid": np.ma.array(inputs["suffix_reference_valid"])},
    ):
        with pytest.raises(ValueError):
            metrics.evaluate(**{**inputs, **changes})


def test_reject_invalid_values_and_raw_bypass_disagreements():
    inputs = _inputs()
    for panel, name, value in (
        ("codes", "small", 4), ("codes", "gated", -1),
        ("likelihood", "context", np.nan), ("likelihood", "shared", np.inf),
        ("likelihood", "context", 1e-12), ("overlap", "readout", -0.1),
        ("overlap", "shuffled", 101), ("suffix", "context", -1), ("suffix", "zero", 200),
        ("stopped", "zero", False), ("suffix_valid", "zero", False),
        ("likelihood", "zero", -2), ("overlap", "zero", 0), ("suffix", "zero", 0),
    ):
        x = inputs[panel][name]
        previous = x.flat[0]
        x.flat[0] = value
        with pytest.raises(ValueError):
            metrics.evaluate(**inputs)
        x.flat[0] = previous
