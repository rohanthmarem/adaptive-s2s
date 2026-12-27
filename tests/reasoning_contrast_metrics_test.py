from collections import Counter
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts.reasoning_contrast_clock import activity, alignment
from scripts.reasoning_contrast_events import Change, Events, Token
from scripts.reasoning_contrast_metrics import (
    ARMS,
    difference,
    repair_pair,
    resolve,
    triple_scores,
)
from scripts.reasoning_contrast_policy import fit, fit_arms
from scripts.reasoning_contrast_score import fit_ami, jittered, partial_evidence, sha
from scripts.reasoning_contrast_source import FRAME, Word


class ContrastEvaluation(TestCase):
    def test_unlabelled_alignment_recovers_injected_lag(self):
        mask = activity([(200000, 420000), (400000, 550000), (900000, 1320000)], 100)
        self.assertEqual(mask.sum(), 39)
        self.assertEqual(alignment(mask, np.roll(mask, 4))["best_audio_lag_ms"], 80)
        self.assertEqual(alignment(mask, np.roll(mask, -2))["best_audio_lag_ms"], -40)

    def test_held_teams_fail_before_annotation_access(self):
        with patch("scripts.reasoning_contrast_score.collect") as read:
            with self.assertRaises(ValueError):
                fit_ami([{"part": "test"}])
            read.assert_not_called()

    def test_exchangeable_null_and_strict_pair_scoring(self):
        p = triple_scores(
            np.array([[2.0, -1.0, -1.0], [0.0, 0.0, 0.0]]), [("sweet", "pie")] * 2, 0.0
        )
        self.assertEqual(
            (p["correct"], p["answered"], p["strict_pair"], p["strict_triple"]),
            (3, 3, 1, 1),
        )
        self.assertAlmostEqual(p["shuffled_expected_strict_pairs"], 1 / 3, places=5)
        r = difference(np.array([0.5, 0.5, 0.5, 0.5]), ["a", "a", "b", "b"])
        self.assertEqual(r["sign_flip_p"], 0.5)

    def test_score_identity_survives_permutation_and_detects_duplication(self):
        data = np.array([[1, 0, 0, 2, 0, 0], [1, 0, 0, -1, 0, 0]])
        archive = {
            "arms": np.array(ARMS),
            "values": data,
            "names": np.array([sha("b"), sha("a")]),
        }
        events = Events({"a": None, "b": None}, [], set(), [], Counter())
        join, scores = resolve(archive, events)
        self.assertEqual(scores["stats"][join["a"]], -1)
        archive["names"][0] = sha("a")
        with self.assertRaises(ValueError):
            resolve(archive, events)

    def test_swap_surgical_for_acoustic_block(self):
        x = np.array(
            [[2.0, 1.0, 0.0], [2.0, -1.0, 0.0], [-2.0, 2.0, 1.0], [-1.0, -3.0, 0.1]]
        )
        model = fit(x, [1, 0, 1, 0])
        signal = partial_evidence(model, x, slice(1, None))
        altered = x.copy()
        altered[:2, 1:] = altered[[1, 0], 1:]
        score = model.score(x)
        np.testing.assert_allclose(
            model.score(altered), score - signal + signal[[1, 0, 2, 3]]
        )
        output = repair_pair({"joint": score, "sound_contribution": signal}, [0], [1])
        self.assertEqual(output["joint"][0], 1)
        self.assertEqual(output["sound_swapped_timing_fixed"][0], 0)

    def test_overlapping_lexical_demands_receive_distinct_controls(self):
        tokens = {k: Token(k, "one", "tea", k, 2_000_000, 3_000_000) for k in "abcd"}
        pool = Events(
            tokens,
            [Change(k, None, False, True) for k in "ab"],
            set(),
            ["c", "d"],
            Counter(),
        )
        pairs = dict(pool.matches("uniform", 8))
        self.assertEqual(set(pairs), set("ab"))
        self.assertEqual(set(pairs["a"] + pairs["b"]), set("cd"))

    def test_frame_shift_has_no_padding_and_centers_are_separate(self):
        rng = np.random.default_rng(249)
        features = {
            "ticks": rng.normal(size=(20, 168)),
            "stats": rng.normal(size=(20, 6)),
        }
        heads = fit_arms(features, [i % 2 for i in range(20)])
        words = [
            Word("t", "test", 20 * FRAME, 28 * FRAME, True),
            Word("u", "cup", 30 * FRAME, 36 * FRAME, True),
        ]
        positions = np.array([w.first for w in words])[:, None] + np.arange(4)
        audio = rng.normal(size=(60, 42))
        scored = dict(jittered(heads, words, positions, audio))
        self.assertTrue(np.isnan(scored["late_ticks"][1]))
        self.assertAlmostEqual(
            scored["early_ticks"][0],
            heads["ticks"].score(audio[positions[0] - 1].ravel()),
        )
        self.assertNotEqual(scored["late_ticks"][0], scored["early_ticks"][0])
