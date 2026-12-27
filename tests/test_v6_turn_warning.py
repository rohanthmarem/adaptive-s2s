import math
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from scripts.v6_turn_warning_data import (
    CFG,
    END,
    GAP,
    NOT_VOICE,
    TIMEOUT,
    UNRATED,
    Corpus,
    OutcomeRow,
    Prefix,
    emotion,
    hash_word,
    histories,
    interaction_data,
    outcomes,
    recount,
)
from scripts.v6_turn_warning_model import (
    SPECS,
    days,
    designs,
    fit,
    forecast,
    loss_grad,
    scale,
    sigmoid,
    weight,
    workspace,
)
from scripts.v6_turn_warning_score import (
    FOCUS,
    censoring,
    cluster_draws,
    discrimination,
    score,
)


def utterance(i, token):
    row = ["0"] * 60
    row[1] = "test prompt"
    row[2] = token
    row[3] = "complete"
    row[20] = "0.75"
    row[25] = "voice"
    row[39] = str(i + 1)
    row[47] = str(i)
    return row


def toy():
    rng = np.random.default_rng(811)
    day = np.repeat(np.arange(7), 12)
    call = np.repeat(np.arange(21), 4)
    target = np.tile([0, 0, 1, 1], 21)
    target[3::8] = TIMEOUT
    blocks = {
        k: rng.normal(size=(len(day), 2)) for spec in SPECS.values() for k in spec
    }
    blocks["words"] /= np.sqrt((blocks["words"] ** 2).sum(axis=1, keepdims=True))
    return Corpus(
        day,
        call,
        target,
        np.tile([0, 1, 0, 1], 21),
        day % 2 == 0,
        np.arange(len(day)) % 4 == 0,
        blocks,
    )


class HorizonTests(unittest.TestCase):
    def test_join_recovers_canonical_order_without_future_inputs(self):
        rows = []
        meta = []
        for c in (1, 2):
            for t in range(2):
                row = utterance(t, "sample")
                row[0] = str(c)
                row[54] = f"synthetic{c}/sample{t}"
                row[55] = "slightlyAngry" if c == 1 and t == 1 else "neutral"
                meta.append(
                    {
                        "call": c,
                        "turn": t,
                        "barge_in": 0,
                        "file": row[54],
                        "low_asr_confidence": -0.75,
                        "asr": hash_word(("sample",)),
                    }
                )
                rows.append(row)

        def load():
            with (
                patch.dict(CFG["known"], current_voice_clips=4, days=2),
                patch.dict(CFG["partition"], excluded_dtmf_only_calls=0),
                patch(
                    "scripts.v6_turn_warning_data.archived_rows",
                    return_value=rows[2:] + rows[:2],
                ),
            ):
                return interaction_data(
                    None, meta, {"csv": "unused", "rows": 4, "calls": 2}
                )

        first = load()
        np.testing.assert_array_equal(first[0], np.arange(4))
        np.testing.assert_array_equal(first[3], [1, END, 0, END])
        rows[1][55] = "neutral"
        rows[1][1] = "changed"
        rows[1][37] = "unknown"
        second = load()
        self.assertEqual(second[3][0], 0)
        for i in (5, 6):
            np.testing.assert_array_equal(first[i][0], second[i][0])
        self.assertFalse(np.array_equal(first[6][1], second[6][1]))

    def test_skip_only_system_prompts(self):
        rows = [
            OutcomeRow(0, "complete", True, 0),
            OutcomeRow(1, "", False, -1),
            OutcomeRow(2, "no match", True, 1),
            OutcomeRow(3, "no input", False, -1),
            OutcomeRow(4, "complete", True, 1),
            OutcomeRow(5, "complete", False, -1),
            OutcomeRow(6, "complete", True, 0),
            OutcomeRow(7, "complete", True, -1),
            OutcomeRow(8, "complete", True, 1),
            OutcomeRow(10, "complete", True, 0),
        ]
        expected = [1, TIMEOUT, NOT_VOICE, UNRATED, 1, GAP, END]
        self.assertEqual(outcomes(rows), expected)
        self.assertEqual(recount(rows), expected)
        for stop in range(1, len(rows)):
            self.assertEqual(outcomes(rows[:stop]), recount(rows[:stop]))

    def test_rater_labels_preserve_unknowns(self):
        self.assertEqual(
            [
                emotion(x)
                for x in [
                    "friendly",
                    "neutral",
                    "slightlyAngry",
                    "angry",
                    "veryAngry",
                    "N",
                    "garbage",
                ]
            ],
            [0, 0, 1, 1, 1, -1, -1],
        )
        with self.assertRaisesRegex(ValueError, "Unknown emotional state"):
            emotion("other")

    def test_annotation_columns_cannot_change_inputs(self):
        raw = utterance(1, "alpha")
        changed = raw.copy()
        for k in [*range(4, 16), 21, 22, 52, 53, 54, 55, 56, 57, 58, 59]:
            changed[k] = "unavailable"
        log, words = Prefix().consume(raw)
        altered = Prefix().consume(changed)
        np.testing.assert_array_equal(log, altered[0])
        np.testing.assert_array_equal(words, altered[1])

    def test_no_match_does_not_reveal_word_string(self):
        first = utterance(0, "alpha")
        first[3] = "no match"
        second = first.copy()
        second[2] = "beta"
        second[32] = "hidden"
        np.testing.assert_array_equal(
            Prefix().consume(first)[1], Prefix().consume(second)[1]
        )
        self.assertFalse(
            np.array_equal(
                Prefix().consume(utterance(1, "alpha"))[1],
                Prefix().consume(utterance(1, "beta"))[1],
            )
        )

    def test_repetitions_are_available_at_anchor_only(self):
        state = Prefix()
        a, _ = state.consume(utterance(0, "alpha"))
        b, _ = state.consume(utterance(1, "alpha"))
        c, _ = state.consume(utterance(2, "beta"))
        self.assertEqual([a[20], b[20], c[20]], [False, True, False])
        self.assertEqual([a[18], b[18], c[18]], [True, False, False])

    def test_history_uses_neither_future_nor_last_call(self):
        values = np.arange(1.0, 9.0)[:, None]
        call = np.array([0] * 5 + [1] * 3)
        last, mean, recent = histories(values, call)
        np.testing.assert_array_equal(last[:, 0], [0, 1, 2, 3, 4, 0, 6, 7])
        np.testing.assert_array_equal(mean[:, 0], [0, 1, 1.5, 2, 2.5, 0, 6, 6.5])
        self.assertEqual(recent[4, 0], 3)
        values[4:] *= 1000
        for changed, original in zip(
            histories(values, call), (last, mean, recent), strict=True
        ):
            np.testing.assert_array_equal(changed[:5], original[:5])


class TrainingTests(unittest.TestCase):
    def test_reused_buffer_matches_independent_training_transforms(self):
        d = toy()
        d.blocks["log"][0, 1] = np.nan
        scratch = workspace(d.blocks)
        scratch.fill(np.nan)
        for train, test in days(d, False):
            w = weight(d.call[train])
            idx = np.r_[train, test]
            for name, x in designs(d.blocks, idx, w, scratch):
                expected = []
                for block in SPECS[name]:
                    raw = d.blocks[block][idx]
                    if block == "words":
                        expected.append(raw)
                        continue
                    sample = raw[: len(w)]
                    norm = w[:, None] / np.sum(w[:, None] * np.isfinite(sample), axis=0)
                    mu = np.nansum(norm * sample, axis=0)
                    sd = np.sqrt(np.nansum(norm * (sample - mu) ** 2, axis=0))
                    expected.append(
                        np.nan_to_num(np.clip((raw - mu) / sd, -5, 5))
                        / math.sqrt(raw.shape[1])
                    )
                np.testing.assert_allclose(x, np.column_stack(expected), atol=1e-12)

    def test_temporal_splits_do_not_overlap(self):
        d = toy()
        for fixed in (False, True):
            folds = list(days(d, fixed))
            self.assertEqual(len(folds), 1 if fixed else 5)
            for fit_ids, held in folds:
                self.assertLess(max(d.day[fit_ids]), min(d.day[held]))
                self.assertFalse(set(d.call[fit_ids]) & set(d.call[held]))
                self.assertTrue((d.target[fit_ids] >= 0).all())
                self.assertTrue((d.target[held] < 0).any())
        broken = d.call.copy()
        broken[-1] = broken[0]
        with self.assertRaisesRegex(ValueError, "repeated call"):
            list(days(replace(d, call=broken), False))

    def test_holdout_perturbation_leaves_all_other_predictions_intact(self):
        d = toy()
        a, b = next(days(d, False))
        result, steps, _ = forecast(d.blocks, a, b, d.target[a], d.call[a])
        d.target[b] = 1
        d.current[:] = 1
        for key, v in d.blocks.items():
            v[b[0]] = -v[b[0]] if key == "words" else v[b[0]] + 500
        changed, new_steps, _ = forecast(d.blocks, a, b, d.target[a], d.call[a])
        self.assertEqual(steps, new_steps)
        for name in result:
            np.testing.assert_array_equal(result[name][1:], changed[name][1:])

    def test_equal_call_mass_and_training_only_imputation(self):
        w = weight(np.array([0, 1, 1, 1]))
        np.testing.assert_allclose(w, [0.5, 1 / 6, 1 / 6, 1 / 6])
        matrix = np.array(
            [[0.0, 1.0], [1.0, 2.0], [2.0, 3.0], [3.0, np.nan], [30.0, -100.0]]
        )
        out = scale(matrix, w)
        self.assertEqual(out[3, 1], 0)
        self.assertAlmostEqual(out[4, 0], 5 / math.sqrt(2))
        self.assertAlmostEqual(out[4, 1], -5 / math.sqrt(2))
        np.testing.assert_array_equal(out[:4], scale(matrix[:4], w))

    def test_optimizer_gradient_matches_finite_difference(self):
        x = np.array([[0.6, 0.3], [0.2, -0.4], [-0.8, 0.1]])
        y = np.array([1, 0, 0])
        w = weight(np.arange(3))
        beta = np.array([-0.3, 0.7, 0.8])
        _, grad = loss_grad(beta, x, y, w, 0.02)
        for k, row in enumerate(np.eye(3)):
            d = row * 1e-6
            hi = loss_grad(beta + d, x, y, w, 0.02)[0]
            lo = loss_grad(beta - d, x, y, w, 0.02)[0]
            self.assertAlmostEqual((hi - lo) / 2e-6, grad[k], places=7)
        fitted, _ = fit(x, y, w)
        self.assertTrue(sigmoid(fitted[0] + np.sum(x[0] * fitted[1:])) > 0.8)
        self.assertLess(np.abs(loss_grad(fitted, x, y, w, 0.002)[1]).max(), 1e-6)


class EvaluationTests(unittest.TestCase):
    def test_tie_groups_preserve_fractional_auroc_and_precision(self):
        result = discrimination(np.array([0, 1, 0, 1]), np.full(4, 0.4))
        self.assertEqual(result, {"average_precision": 0.5, "auroc": 0.5})
        self.assertIsNone(discrimination(np.zeros(3), np.ones(3))["auroc"])

    def test_primary_sign_and_switches(self):
        d = toy()
        eligible = d.target >= 0
        reference = np.full(len(d.day), 0.5)
        p = np.where(d.target > 0, 0.8, 0.2)
        rows = {name: reference for name in FOCUS} | {"joint": p}
        result = score(d, rows, eligible, FOCUS, 150)
        gain = result["gains"]["joint_over_past"]["brier_reduction"]
        self.assertAlmostEqual(gain["estimate"], 0.21)
        np.testing.assert_allclose(gain["paired95"], [0.21, 0.21])
        self.assertEqual(result["arms"]["joint"]["pooled"]["fp"], 0)
        self.assertEqual(result["arms"]["joint"]["within_call_auroc"], 1.0)

    def test_unobserved_alert_bounds_and_equal_threshold(self):
        d = toy()
        offered = np.ones(len(d.day), bool)
        rows = {name: np.zeros(len(d.day)) for name in FOCUS}
        rows["joint"][d.target < 0] = 1 / 3
        censor = censoring(d, rows, offered)
        self.assertEqual(
            censor["unobserved_alerts"]["joint"], int((d.target < 0).sum())
        )
        lo, hi = censor["joint_over_past_all_opportunities_call_value_bounds_per100"]
        self.assertLess(lo, 0)
        self.assertAlmostEqual(hi, -2 * lo)

    def test_call_bootstrap_preserves_matched_candidates(self):
        stats = np.arange(20, dtype=float).reshape(10, 1, 2)
        sampled = cluster_draws(np.concatenate((stats, stats + 1), axis=1), 300)
        np.testing.assert_allclose(sampled[:, 1] - sampled[:, 0], 1.0)
        self.assertEqual(sampled.shape, (300, 2, 2))
        indices = np.random.default_rng(CFG["evaluation"]["seed"]).integers(
            10, size=(300, 10), dtype=np.int32
        )
        np.testing.assert_allclose(sampled[:, 0], stats[indices].mean(axis=1)[:, 0])
