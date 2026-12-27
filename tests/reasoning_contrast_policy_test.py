import math
from unittest import TestCase

import numpy as np

from scripts.reasoning_contrast_policy import (
    Head,
    attribute,
    choose_slot,
    context_features,
    fit,
    tick_features,
)


class ContrastPolicy(TestCase):
    def test_hypotheses_only_quote_heard_words(self):
        words = ("dark", "green", "coat")
        self.assertEqual(attribute(words, 3).focus, 0)
        self.assertIn("dark green coat", attribute(words, 3).render())
        self.assertTrue(attribute(words, 3).render().endswith("?"))
        self.assertEqual(attribute(words, -2).action, "whole")
        for score in (0.1, 0, -0.1, math.nan, math.inf):
            self.assertIsNone(attribute(words, score))
        self.assertIsNone(attribute(("blue",), 4))
        self.assertIsNone(attribute(("dark", "co-"), 5))

    def test_slot_selection_preserves_order_and_can_decline(self):
        for words, evidence in [(("for", "five"), (-1, 3)), (("five", "for"), (3, -1))]:
            plan = choose_slot(words, evidence)
            self.assertEqual(plan.words, words)
            self.assertIn("“five”", plan.render())
            self.assertNotIn("“for”", plan.render())
        for values in [(1.0, 1.0), (2.9, 2.8), (-2.0, -4.0), (math.nan, 4.0)]:
            self.assertIsNone(choose_slot(("five", "more"), values))
        self.assertIsNone(choose_slot(("five", "Five"), (0.0, 4.0)))
        self.assertIsNone(choose_slot(("two", "five"), (4.0,)))

    def test_class_weights_and_training_only_imputation(self):
        x = np.array([[-2.0, 3.0, np.nan], [-1.0, 3.0, np.nan], [2.0, 3.0, np.nan]])
        m = fit(x, [0, 0, 1])
        self.assertGreater(m.score(x)[2], m.score(x)[0])
        self.assertAlmostEqual(m.score(m.mean), m.score([np.nan] * 3))
        np.testing.assert_allclose(m.score(x), Head.read(m.export()).score(x))
        np.testing.assert_allclose(m.score(x)[0], m.score(x[:1])[0])
        with self.assertRaises(ValueError):
            fit(x, [1, 1, 1])

    def test_context_does_not_consume_role_actor_or_trial_id(self):
        example = {
            "phrase": ("muted", "lamp"),
            "pitch": None,
            "intensity": 4,
            "duration": 0.05,
        }
        a = context_features([example])
        b = context_features(
            [
                example
                | {
                    "id": "opaque",
                    "context": "New",
                    "speaker": "hidden",
                    "item": "hidden",
                    "prominence": 7,
                }
            ]
        )
        for k in a:
            np.testing.assert_equal(a[k], b[k])
        self.assertEqual(a["sound"].shape, (1, 2))
        self.assertTrue(np.isnan(a["sound"][0, 0]))

    def test_unvoiced_frames_do_not_invent_pitch(self):
        tick = np.zeros((2, 4, 42))
        tick[0, :, 34] = 4
        tick[1, 0, 34] = -1
        tick[1, 0, 36] = 1
        features = tick_features(tick)
        self.assertEqual(features["ticks"].shape, (2, 168))
        np.testing.assert_array_equal(features["stats"][:, 2:4], [[0, 0], [-1, -1]])
        with self.assertRaises(ValueError):
            tick_features(tick[:, :3])
