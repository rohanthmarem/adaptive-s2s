import json

import numpy as np
import pytest

from scripts import v6_quartet_contrasts as quartet
from scripts import v6_tone_attention_metrics as metrics
from scripts import v6_tone_metrics as prior


def _ids(tokens, stop=248046):
    row = np.full(192, -1, dtype=np.int64)
    row[:len(tokens)] = tokens
    if stop is not None:
        row[len(tokens)] = stop
    return row


def _decode(tokens):
    assert isinstance(tokens, list)
    assert all(type(i) is int and 0 <= i < prior.VOCAB for i in tokens)
    if 19 in tokens:
        raise ValueError("unreadable")
    return "".join({17: " ", 18: "!"}.get(i, chr(97 + i % 16)) for i in tokens)


def _inputs():
    targets = np.tile(np.stack([_ids([k] * 32) for k in range(4)]), (73, 1, 1))
    generated = {arm: targets[:, [0] * 4].copy() for arm in metrics.ARMS}
    generated["context"] = targets.copy()
    flat = np.where(targets[:, None] == -1, 0, -2).astype(np.float32)
    scores = {arm: np.repeat(flat, 4, axis=1) for arm in metrics.ARMS}
    for i in range(4):
        scores["context"][:, i, i, 32] = -1
    return {
        "targets": targets,
        "components": np.maximum(0, np.arange(73, dtype=np.int64) - 14),
        "generated": generated,
        "token_logp": scores,
        "stops": [248046, 248044],
        "decode": _decode,
    }


def _paths(rows, failed=None):
    if failed is None:
        failed = np.zeros((73, 4), bool)
    return metrics._paths(rows, metrics._decoder(_decode), failed)


def test_all_pairs_terminal_teacher_preference_and_p36_parity():
    inputs = _inputs()
    for panel in ("token_logp", "generated"):
        for x in inputs[panel].values():
            x.flags.writeable = False
    inputs["targets"].flags.writeable = False
    result = metrics.evaluate(**inputs)
    assert result["promote"] is False
    assert "gate" not in result
    json.dumps(result, allow_nan=False)
    report = result["metrics"]
    assert report["labels"] == ["neutral", "happy", "sad", "angry"]
    assert report["pairs"] == 438 and report["rows"] == 292
    assert report["components"] == 59 and report["queries"] == 73
    assert report["seed"] == 291780 and report["draws"] == 10000
    assert report["margin"] == 1e-6
    assert report["secondary_available"] is True
    for name in ("window", "overlap", "likelihood"):
        panel = report[name]
        assert panel["arms"]["context"]["both_count"] == 438
        assert panel["arms"]["context"]["both"] == 1
        assert set(panel["paired"]) == {"shuffled", "shared", "final_only", "readout", "zero"}
        for arm, row in panel["paired"].items():
            assert panel["arms"][arm]["both_count"] == 0
            assert row["both"] == {
                "total": 438, "context_count": 438, "control_count": 0,
                "context_only": 438, "control_only": 0, "both_correct": 0,
                "neither_correct": 0, "delta": 1, "low": 1, "high": 1,
            }
    assert report["likelihood"]["arms"]["context"]["diagonal"] == pytest.approx(-2 + 1 / 33)
    assert report["window"]["arms"]["context"]["eligible_pairs"] == 438
    diagnostics = result["diagnostics"]["arms"]["context"]
    assert diagnostics["lexical_stop_count"] == 292
    assert diagnostics["trigram_repetition"] == 29 / 30
    targets = inputs["targets"]
    references = [[_decode(row[:32].tolist()) for row in q] for q in targets]
    overlap, summary = prior._greedy(
        targets, *prior._lengths(targets, inputs["stops"]), references, _decode
    )
    for key, x in summary.items():
        assert diagnostics[key] == pytest.approx(x)
    for key, values in quartet._grade(overlap).items():
        assert report["overlap"]["arms"]["context"][key] == pytest.approx(values.mean())


def test_decoded_window_ignores_both_prefix_and_suffix_and_requires_two_strict_wins():
    inputs = _inputs()
    targets = inputs["targets"]
    generated = inputs["generated"]["context"]
    for k in range(4):
        other = (k + 1) % 4
        targets[0, k] = _ids([k] * 182)
        generated[0, k] = _ids([other] * 8 + [k] * 24 + [other] * 150)
        targets[1, k] = generated[1, k] = _ids([k] * 8 + [7] * 24 + [k] * 120)
    hits, eligible = metrics._window(_paths(generated), _paths(targets))
    assert eligible == 438
    assert hits[0].all() and not hits[1].any()
    assert hits.sum() == 432
    scores = np.zeros((3, 4, 4))
    scores[:, 0, 0] = 1
    scores[:, 1, 1] = [0, 1e-6, np.nextafter(1e-6, 1)]
    assert metrics._both(scores)[:, 0].tolist() == [False, False, True]
    assert quartet._grade(scores[:1])["direction"][0] > 0


def test_no_pair_exclusions_and_last_position_terminal_is_natural():
    inputs = _inputs()
    generated = inputs["generated"]["context"]
    generated[0, 0] = _ids([0] * 31)
    generated[1, 0] = _ids([])
    generated[2, 0] = _ids([0] * 192, None)
    generated[3, 0] = _ids([248045] + [0] * 31)
    generated[4, 0] = _ids([0] * 32 + [248319])
    generated[6, 0] = _ids([0] * 8 + [17] * 24)
    generated[7, 0] = _ids([0] * 8 + [18] * 24)
    generated[8, 0] = _ids([19] * 32)
    generated[9, 0] = _ids([0] * 38, None)
    generated[10, 0] = _ids([0] * 191, 248044)
    generated[11, 0] = _ids([0] * 32, 248044)
    failed = {name: np.zeros((73, 4), bool) for name in metrics.ARMS}
    failed["context"][5, 0] = True
    result = metrics.evaluate(**inputs, failed=failed)
    row = result["metrics"]["window"]["arms"]["context"]
    assert row == {
        "eligible_pairs": 408, "ineligible_pairs": 30, "both_count": 408, "both": 408 / 438,
    }
    assert result["metrics"]["overlap"]["arms"]["context"]["both_count"] > 408
    assert result["metrics"]["likelihood"]["arms"]["context"]["both_count"] == 438
    stats = result["diagnostics"]["arms"]["context"]
    assert stats["lexical_stop_count"] == 292 - 6
    assert stats["stop_at_cap_count"] == 1
    assert stats["special_count"] == 2
    assert stats["failed_count"] == 1
    assert stats["window_blank_count"] == 2
    assert stats["window_nonlexical_count"] == 1
    assert stats["incomplete_count"] == 1
    assert stats["no_eos_count"] == 3
    assert stats["capped_count"] == 1
    assert stats["capped"] == 1 / 292


def test_bad_targets_lose_their_pairs_without_inventing_teacher_eos():
    inputs = _inputs()
    targets = inputs["targets"]
    targets[0, 1] = _ids([1] * 31)
    targets[1, 1] = _ids([1] * 192, None)
    targets[2, 1] = _ids([1] * 50, None)
    targets[3, 1] = _ids([1] * 32 + [248047])
    targets[4, 1] = _ids([17] * 32)
    targets[5, 1] = _ids([])
    for scores in inputs["token_logp"].values():
        scores.fill(0)
    result = metrics.evaluate(**inputs)
    report = result["metrics"]
    assert report["window"]["arms"]["context"]["both_count"] == 438 - 18
    assert report["window"]["arms"]["context"]["both"] == 420 / 438
    assert report["window"]["paired"]["zero"]["both"]["total"] == 438
    assert report["secondary_available"] is False
    assert report["overlap"] is report["likelihood"] is None
    assert result["diagnostics"]["targets"]["window_eligible_count"] == 292 - 6


def _check_interval(actual, observed, samples):
    low, high = np.quantile(samples, [0.025, 0.975], method="linear")
    assert actual["delta"] == pytest.approx(observed, abs=1e-14)
    assert actual["low"] == pytest.approx(low, abs=1e-14)
    assert actual["high"] == pytest.approx(high, abs=1e-14)


def test_same_component_draws_across_all_controls_and_pooled_trigram_ratios():
    inputs = _inputs()
    generated = inputs["generated"]
    generated["context"][15:] = _ids([4, 5, 6, 248045])
    for name in metrics.CONTROLS:
        generated[name][:15] = _ids([1, 2, 3, 4])
        generated[name][15:] = _ids([9] * 5)
    inputs["token_logp"]["context"][15:] = inputs["token_logp"]["zero"][15:]
    result = metrics.evaluate(**inputs)
    draws = np.random.default_rng(291780).integers(59, size=(10000, 59))
    large = (draws == 0).sum(1)
    a, b = 15 * large, 59 - large

    def pooled(n, m):
        return 29 * n / (30 * n + 2 * m) - 2 * m / (2 * n + 3 * m)

    for control in metrics.CONTROLS:
        for name in ("window", "overlap", "likelihood"):
            row = result["metrics"][name]["paired"][control]["both"]
            assert row["context_only"] == 90
            assert row["neither_correct"] == 348
            _check_interval(row, 15 / 73, a / (a + b))
        diag = result["diagnostics"]["paired"][control]
        _check_interval(diag["lexical_stop"], -58 / 73, -b / (a + b))
        _check_interval(diag["trigram_repetition"], pooled(15, 58), pooled(a, b))


def test_paired_disagreements_and_exact_cancellation():
    inputs = _inputs()
    targets = inputs["targets"]
    generated = inputs["generated"]
    generated["readout"] = targets.copy()
    generated["readout"][0, 0] = _ids([])
    generated["context"][1, 0] = _ids([])
    generated["readout"][2, 3] = generated["context"][2, 3] = _ids([])
    paired = metrics.evaluate(**inputs)["metrics"]["window"]["paired"]["readout"]["both"]
    assert paired["both_correct"] == 429
    assert paired["neither_correct"] == 3
    assert paired["control_only"] == paired["context_only"] == 3
    assert paired["low"] == paired["high"] == paired["delta"] == 0


def test_all_empty_no_trigrams():
    inputs = _inputs()
    for rows in inputs["generated"].values():
        rows[:] = _ids([])
    result = metrics.evaluate(**inputs)
    for row in result["diagnostics"]["arms"].values():
        assert row["trigrams"] == row["repeated_trigrams"] == row["lexical_stop_count"] == 0
        assert row["trigram_repetition"] == 0
    for row in result["diagnostics"]["paired"].values():
        assert row["trigram_repetition"] == {"delta": 0, "low": 0, "high": 0}
    assert result["metrics"]["window"]["arms"]["context"]["both_count"] == 0
    assert result["metrics"]["overlap"]["arms"]["context"]["both_count"] == 0


def test_wrong_panel_or_mask_does_not_change_the_registered_population():
    inputs = _inputs()
    invalid = [
        {"labels": list(reversed(metrics.LABELS))},
        {"stops": [248044, 248046]},
        {"components": np.arange(73, dtype=np.int64)},
        {"components": inputs["components"].astype(np.int32)},
        {"targets": inputs["targets"][:-1]},
        {"targets": np.ma.array(inputs["targets"])},
        {"failed": {}},
        {"failed": {name: np.zeros((73, 4), np.int64) for name in metrics.ARMS}},
        {"generated": {**inputs["generated"], "oracle": inputs["targets"]}},
        {"token_logp": {k: v for k, v in inputs["token_logp"].items() if k != "final_only"}},
        {"token_logp": {**inputs["token_logp"], "zero": np.zeros((73, 4, 4))}},
    ]
    for change in invalid:
        with pytest.raises(ValueError):
            metrics.evaluate(**{**inputs, **change})


def test_out_of_range_interior_padding_and_tokens_after_stop_are_layout_errors():
    rows = _inputs()["targets"]
    for pos, value in ((0, -2), (0, 248320), (5, -1), (33, 7), (7, 248044)):
        broken = rows.copy()
        broken[0, 0, pos] = value
        with pytest.raises(ValueError):
            _paths(broken)
        broken[1, 0] = _ids([0] * 32, None)
        with pytest.raises(ValueError):
            _paths(broken)


def test_invalid_teacher_scores_and_inconsistent_bypass_rejected():
    inputs = _inputs()
    scores = inputs["token_logp"]
    for pos, value in ((0, np.nan), (0, -np.inf), (12, 1e-4), (33, -1)):
        row = scores["context"][0, 0, 0]
        old = row[pos]
        row[pos] = value
        with pytest.raises(ValueError, match="log probabilities"):
            metrics.evaluate(**inputs)
        row[pos] = old
    scores["zero"][0, 0, 0, 0] = -3
    with pytest.raises(ValueError, match="Bypass"):
        metrics.evaluate(**inputs)
    scores["zero"][0, 0, 0, 0] = -2
    inputs["generated"]["zero"][0, 0, 0] = 1
    with pytest.raises(ValueError, match="Bypass"):
        metrics.evaluate(**inputs)
