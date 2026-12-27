import json
import sys
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from reasoning_gap_audit import independent_gaps
from reasoning_gap_data import ACTIONS, CLOCK
from reasoning_gap_diagnostics import (
    CAPS,
    PLAN,
    TRANSFER,
    Tracked,
    compact,
    compare,
    constrain,
    outcomes,
)
from reasoning_gap_match import COSTS
from reasoning_gap_model import ARMS, WEIGHTS, Moments
from reasoning_gap_recount import diagnostic_counts, handover_opportunities
from reasoning_gap_reference import Word, timeline
from reasoning_gap_replay import gap_coverage, measure
from reasoning_gap_secondary import idle_targets, score


def scenario():
    entries = [
        (0, 10, "A", 4, "a"),
        (30, 50, "B", 6, "b"),
        (108, 115, "A", 7, "c"),
        (117, 121, "A", 7, "c"),
        (150, 171, "D", 1, "d"),
    ]
    words = [(a * CLOCK, b * CLOCK, c, code, act) for a, b, c, code, act in entries]
    ref = timeline(
        [Word(a, b, c, act, code) for a, b, c, code, act in words], [], Counter()
    )
    return ref, independent_gaps(words)


class SecondaryTests(unittest.TestCase):
    def test_idle_only_rewards_first_supported_long_gap(self):
        ref, _ = scenario()
        stops = np.array([10, 50, 70])
        limits = np.array([19, 10, 30])
        waits = np.broadcast_to(np.array(ACTIONS), (3, len(ACTIONS)))
        result = idle_targets(ref, stops, limits)
        expected = measure(ref, stops, limits, waits)["idle_gain_us"] / 1_600_000
        np.testing.assert_allclose(result.sum(0), expected)
        self.assertEqual(np.count_nonzero(result), 1)
        self.assertAlmostEqual(float(result[1, 0]), (1600 - 224) / 1600)

    def test_narrow_margin_and_new_speaker_clock(self):
        ref, (gaps, _, last) = scenario()
        waits = np.array([[7, 15, 19, 23, 27, 31, 35]])
        stops = np.array([10])
        limits = np.array([33])
        observed = outcomes(ref, stops, limits, waits, 190)
        np.testing.assert_array_equal(observed["handover_near"], [0, 1, 1, 0, 0, 0, 0])
        np.testing.assert_array_equal(observed["incoming"], [0, 0, 0, 1, 0, 0, 0])
        np.testing.assert_array_equal(observed["renewal"], [0, 0, 0, 0, 1, 1, 0])
        for i, column in enumerate(waits.T):
            check = diagnostic_counts(gaps, last, [(10, 43)], column, 190)
            for name, values in observed.items():
                self.assertEqual(check[name], values[i])

    def test_no_false_renewal_from_end_of_recording(self):
        ref, _ = scenario()
        x = np.array([10])
        waits = np.array([[7]])
        for limit, frames, returning, censored in [
            (16, 26, 0, 1),
            (16, 27, 1, 0),
            (17, 27, 0, 0),
            (17, 28, 0, 0),
        ]:
            result = outcomes(ref, x, np.array([limit]), waits, frames)
            self.assertEqual(result["renewal"][0], returning)
            self.assertEqual(result["renewal_censored"][0], censored)

    def test_unsampled_transfers_remain_in_denominator(self):
        ref, (gaps, _, _) = scenario()
        counts = handover_opportunities(gaps, [(10, 21)])
        self.assertEqual(counts["gaps"], 2)
        self.assertEqual(counts["not_reachable"], 1)
        self.assertEqual(
            dict(counts), gap_coverage(ref, np.array([10]), np.array([11]))["handover"]
        )

    def test_same_design_makes_averaged_fit_exact(self):
        rng = np.random.default_rng(236)
        first, second = (rng.normal(size=(72, 13)) for _ in range(2))
        data = (rng.normal(size=(72, 3)), rng.normal(size=(72, 5)))
        solutions = []
        for y in (first, second, (first + second) / 2):
            stats = Moments.empty((3, 5), 13)
            stats.add(data, y, 0.25)
            solutions.append(stats.fit())
        np.testing.assert_allclose(
            (solutions[0] + solutions[1]) / 2, solutions[2], atol=1e-12
        )

    def test_both_caps_and_explicit_static_fallback(self):
        curves = {
            "fixed": np.tile(CAPS, (13, 1)),
            "raw": CAPS + np.array([[-10, -10, 1], [-4, -2, -1], [-2, -6, 0]]),
            "vad": CAPS + np.array([[-1, 2, -3], [1, -1, -3]]),
        }
        result = constrain(curves)
        self.assertEqual(result["raw"][COSTS[0]], ["raw", 1])
        self.assertEqual(result["raw"][COSTS[1]], ["raw", 2])
        self.assertEqual(list(result["vad"].values()), [["fixed", 3], ["fixed", 3]])
        curves["fixed"][3] += 1
        with self.assertRaises(AssertionError):
            constrain(curves)

    def test_held_score_requires_both_locks_before_references(self):
        with (
            patch(
                "reasoning_gap_secondary.frozen_rows",
                side_effect=ValueError("unsealed"),
            ),
            patch("reasoning_gap_study.score") as primary,
            patch("reasoning_gap_secondary.annotation_archive") as labels,
        ):
            with self.assertRaisesRegex(ValueError, "unsealed"):
                score()
            primary.assert_not_called()
            labels.assert_not_called()

    def test_int8_storage_accounts_for_scales_bias_and_zero_blocks(self):
        models = {}
        for name, widths in PLAN["quantization"]["blocks"].items():
            matrix = np.zeros((sum(widths) + 1, 2), np.float64)
            matrix[0] = [127e-5, 4]
            matrix[1] = [-50e-5, 2]
            matrix[-1] = [0.123, 0.33]
            models[name] = matrix
        compacted, sizes = compact(models)
        for key, w in compacted.items():
            expected = models[key]
            self.assertEqual(w.dtype, np.float32)
            widths = PLAN["quantization"]["blocks"][key]
            self.assertEqual(
                sizes[key]["packed"], 2 * (sum(widths) + 4 * len(widths) + 4)
            )
            self.assertAlmostEqual(w[1, 0], expected[1, 0])
            np.testing.assert_array_equal(w[-1], expected[-1].astype(np.float32))
            self.assertTrue(np.all(w[2:-1] == 0))

    def test_full_transfer_tracks_all_controls_and_changed_actions(self):
        ref, _ = scenario()
        team = Tracked()
        fixed = np.array(ACTIONS, dtype=np.int16)[None, :]
        matrix = np.full((1, len(WEIGHTS)), 7, dtype=np.int16)
        original = {key: fixed if key == "fixed" else matrix for key in ARMS}
        packed = {"packed_" + name: np.array([[7, 27]]) for name in TRANSFER}
        row = SimpleNamespace(length=200 * CLOCK, count=200)
        selected = {
            name: {k: [name, j] for j, k in enumerate(COSTS)} for name in ARMS[1:]
        }
        args = (row, ref, np.array([10]), np.array([19]))
        for _ in range(2):
            team.add(*args, original)
            team.quantized(*args, original, packed, [0, 1])
        data = compare([team] * 5, [team] * 5, selected, selected)
        info = data["quantization"]["packed_gamma_int8"][COSTS[1]]
        self.assertEqual(info["counts"]["cancelled_instead"], 10)
        self.assertEqual(info["counts"]["decisions_changed"], 10)
        self.assertEqual(set(data["primary"]["team_mean"]), set(ARMS))
        self.assertEqual(data["primary"]["team_mean"]["fixed"][0][1], 912)
        json.dumps(data, allow_nan=False)
