import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from benchmark_reasoning_floor import KEYS, donors, invalidations
from reasoning_floor_context import (
    NATIVE,
    POOL,
    SLICES,
    STATE,
    WIDTH,
    Timeline,
    coverage,
)
from reasoning_floor_data import Word
from reasoning_floor_model import (
    ARMS,
    ARMS_INDEX,
    COMBINATIONS,
    DT,
    Model,
    acoustic,
    contrasts,
    normalize_logits,
    summarize,
)
from reasoning_floor_score import (
    act,
    comparison,
    confusion,
    contrast,
    fixed_budget,
    score_actions,
    utility,
)


def records(n):
    meta = np.empty(n, KEYS)
    for i in range(n):
        meta[i] = (str(i), "team_03", "speakerA", "yeah", 4, False, True)
    return meta


class FloorFeatureTests(unittest.TestCase):
    def setUp(self):
        self.left = Word("l", "partner", "could", 100_000, 300_000)
        self.mid = Word("m", "other", "reduce", 320_000, 700_000)
        self.word = Word("w", "speaker", "yeah", 450_000, 780_000)
        self.after = Word("a", "speaker", "now", 780_000, 1_200_000)

    def test_future_and_partial_words_are_invisible(self):
        events = [self.left, self.mid, self.word]
        expected = Timeline(events).at(self.word)
        self.assertTrue(expected.overlap)
        alternate = [self.left, replace(self.mid, text="other"), self.word, self.after]
        self.assertEqual(Timeline(alternate).at(self.word), expected)
        self.assertEqual(Timeline(events).delayed_activity(2), 0)
        self.assertEqual(Timeline(alternate).delayed_activity(2), 1)
        alternate[-1] = replace(self.after, start=940_000)
        self.assertEqual(Timeline(alternate).delayed_activity(2), 0)
        alternate[1] = replace(self.mid, end=800_000)
        past = Timeline(alternate).at(self.word)
        alternate[1] = replace(self.mid, end=3_000_000, text="cannot")
        self.assertEqual(Timeline(alternate).at(self.word), past)
        self.assertNotEqual(past, expected)

    def test_no_speaker_or_recording_features(self):
        old = [self.left, self.mid, self.word]
        new = [
            replace(item, key="other" + item.key, speaker="new" + item.speaker)
            for item in old
        ]
        self.assertEqual(Timeline(old).at(old[-1]), Timeline(new).at(new[-1]))

    def test_overlaps_count_only_once(self):
        items = [self.left, replace(self.mid, start=200_000)]
        self.assertEqual(coverage(items, 200_000, 400_000), 1)
        self.assertEqual(coverage(items, 500_000, 900_000), 0.5)
        self.assertEqual(coverage(items, 700_000, 800_000), 0)

    def test_pooling_is_order_sensitive_and_stable_for_single_ticks(self):
        x = np.arange(4, dtype=DT)[:, None] * np.ones(NATIVE, dtype=DT)
        before = np.empty(POOL, DT)
        after = np.empty_like(before)
        summarize(x, before)
        summarize(x[::-1], after)
        np.testing.assert_allclose(before[: 2 * NATIVE], after[: 2 * NATIVE])
        np.testing.assert_array_max_ulp(
            before[2 * NATIVE : 3 * NATIVE], -after[2 * NATIVE : 3 * NATIVE], maxulp=1
        )
        self.assertTrue(np.all(before[2 * NATIVE : 3 * NATIVE] > 0))
        np.testing.assert_equal(contrasts(1), np.zeros((2, 1)))
        summarize(x[:1], before)
        self.assertTrue(np.isfinite(before).all())
        self.assertEqual(float(before.sum()), 0.0)

    def test_wrong_hidden_alignment_is_rejected(self):
        hidden = np.ones((3, STATE), DT)
        with self.assertRaisesRegex(ValueError, "Misaligned"):
            acoustic(
                np.empty(WIDTH, DT),
                np.empty((8, NATIVE), DT),
                hidden,
                np.ones(STATE),
                np.empty((STATE, NATIVE)),
            )

    def test_clock_roles_and_support(self):
        for name, groups in zip(ARMS, COMBINATIONS, strict=True):
            self.assertEqual("lag" in groups, name.endswith("160"))
            self.assertEqual("raw" in groups, name in ("raw", "fused", "fused160"))
            self.assertEqual(
                "guided" in groups, name in ("guided", "fused", "fused160")
            )

    def test_invalid_identity_never_becomes_an_acoustic_donor(self):
        meta = records(7)
        meta["speaker"][0] = "other"
        meta["ticks"][1] = 3
        meta["word"][2] = "oh"
        meta["overlap"][3] = True
        source = donors(meta)
        self.assertEqual(list(source), [0, 1, 2, 3, 5, 6, 4])
        self.assertEqual(sorted(source), list(range(7)))

    def test_missing_signal_and_bad_values_defer(self):
        m = Model(
            np.zeros(WIDTH, DT),
            np.ones(WIDTH, DT),
            np.zeros((WIDTH, 4 * len(ARMS)), DT),
            np.ones(len(ARMS), DT),
        )
        self.assertEqual(m.provisional(np.ones(WIDTH - 1, DT)), 3)
        self.assertEqual(m.provisional(np.full(WIDTH, np.nan, DT)), 3)
        self.assertEqual(m.provisional(np.zeros(WIDTH, DT)), 3)
        x = np.zeros((4, WIDTH), DT)
        x[:, SLICES["lag"]] = np.arange(4)[:, None]
        z = m.predict(x)
        _, source = invalidations(m, x, records(4), z, [(3, 0)] * 4)
        self.assertEqual(len(set(source)), 4)
        m.weights[-1, 4 * ARMS_INDEX["context"]] = 2
        with self.assertRaisesRegex(ValueError, "future"):
            invalidations(m, x, records(4), m.predict(x), [(3, 0)] * 4)


class Measurements(unittest.TestCase):
    def test_role_and_defer_costs(self):
        truth = np.array([0, 1, 2, 3, 3])
        actions = np.array([0, 2, 3, 3, 0])
        np.testing.assert_equal(utility(truth, actions), [1, -3, 0, 0, -3])
        values = score_actions(truth, actions)
        self.assertEqual(values["routed"], 3)
        self.assertEqual(values["wrong"], 2)
        self.assertEqual(values["utility_per100"], -100)
        self.assertEqual(confusion(truth, actions)[3], [1, 0, 0, 1])

    def test_threshold_has_no_forced_response(self):
        probs = np.array(
            [[0.75, 0.1, 0.1, 0.05], [0.73, 0.12, 0.09, 0.06], [0.1, 0.05, 0.05, 0.8]]
        )
        np.testing.assert_equal(act(probs), [0, 3, 3])
        scores = normalize_logits(np.array([[1e6, 0, -1e6, 0]], DT))
        self.assertEqual(scores.max(), 1)

    def test_same_budget_with_ties_and_cluster_sizes(self):
        meta = records(21)
        meta["team"][:9] = "team_13"
        p = np.full((len(meta), 4), 0.25)
        pred = fixed_budget(p, meta)
        self.assertEqual(sum(pred[:9] != 3), 1)
        self.assertEqual(sum(pred[9:] != 3), 2)

    def test_opposite_pairs_require_all_four_keys(self):
        meta = records(4)
        meta["word"][3] = "wow"
        y = np.array([0, 2, 0, 2])
        p = np.eye(4)[y]
        result = contrast(y, {"test": p}, meta)
        self.assertEqual(result["pairs"], 1)
        self.assertEqual(result["arms"]["test"]["both_routed_correct"], 1)
        self.assertEqual(result["arms"]["test"]["rank_correct"], 1)

    def test_exact_sign_flip_at_team_not_event_level(self):
        groups = np.repeat(np.arange(7), [1, 2, 3, 4, 5, 6, 7])
        effect = comparison(groups, np.ones(len(groups)))
        self.assertEqual(effect["mean_utility_difference_per100"], 100)
        self.assertEqual(effect["positive_teams"], 7)
        self.assertEqual(effect["sign_flips"], 128)
        self.assertAlmostEqual(effect["one_sided_p"], 1 / 128, places=5)
        self.assertEqual(comparison(groups, np.zeros(len(groups)))["one_sided_p"], 1)
