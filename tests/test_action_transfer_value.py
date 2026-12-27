import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import action_transfer_replay as prior
import action_transfer_value as v
import action_transfer_value_model as m
import action_transfer_value_study as study


def ledger():
    return v.Tape(
        np.array([1, 0, -1, 1, 1, -1, -1]),
        np.array([0, 0, 0, 96, 416, 32, 0]),
        np.array([416, 416, 416, 416, 416, 416, 64]),
        np.array([0, 0, 0, 0, 1, 1, 1]),
        np.array([3, 3]),
    )


def toy_service():
    return v.Service.of([48, 200], [112, 850])


class ClocksTest(unittest.TestCase):
    def test_measured_post_prefix_clocks(self):
        service = v.Service.load()
        self.assertEqual(len(service.token), 144)
        self.assertLess(service.phrase.min(), 416)
        self.assertGreater(service.phrase.max(), 416)
        self.assertAlmostEqual(service.work[0], 0)
        self.assertLess(service.work[416], 416)
        self.assertGreater(service.work[416], 400)

    def test_bad_clock(self):
        for tokens, phrases in (([0], [8]), ([10], [9]), ([10], []), ([10], [np.nan])):
            with self.assertRaises(ValueError):
                v.Service.of(tokens, phrases)

    def test_gate_silence_does_not_buy_a_future_frame(self):
        levels = np.zeros(21, dtype=int)
        levels[6] = v.ON
        self.assertEqual(v.observe(levels, 224), (0, 416))
        levels[20] = v.ON
        self.assertEqual(v.observe(levels, 224), (0, 416))
        levels[19] = v.ON
        self.assertEqual(v.observe(levels, 224), (416, 416))
        levels[7] = v.ON
        self.assertEqual(v.observe(levels, 224), (32, 416))
        self.assertEqual(v.observe(levels[:7], 224), (0, 0))

    def test_unknown_and_unconditional_denominator(self):
        tape = ledger()
        service = toy_service()
        stage = np.zeros(len(tape.grade), int)
        result, by_source = v.marks(tape, stage, service)
        self.assertEqual(result["launched"], 7)
        self.assertEqual(result["false"], 1)
        self.assertEqual(result["acoustic_abort"], 3)
        self.assertEqual(result["unaligned_abort"], 1)
        self.assertEqual(result["canceled"], 4)
        self.assertEqual(result["unknown"], 2)
        self.assertEqual(result["potential"], 1)
        self.assertEqual(result["truncated_charged"], 1)
        self.assertEqual(result["saved_ms"], (112 + 416) / 2)
        self.assertEqual(result["ms_per_complete"], 264 / 6)
        self.assertEqual(result["worker_ms"], 264 * 5 + 96 + 32)
        self.assertEqual(by_source[:, 0].tolist(), [264, 0])

    def test_censoring_and_onset_prevent_later_attempts(self):
        tape = ledger()
        self.assertEqual(tape.alive[3].tolist(), [True, False, False, False])
        self.assertEqual(tape.alive[6].tolist(), [True, False, False, False])
        self.assertEqual(tape.outcomes().tolist(), [4, 5, 6, 0, 3, 0, 6])
        late = np.ones(len(tape.grade), int)
        with self.assertRaises(ValueError):
            v.marks(tape, late, toy_service())

    def test_prompt_and_completion_sensitivities(self):
        table = v.service_stress(ledger(), np.zeros(7, int), toy_service())
        row = table[0]
        self.assertEqual(row["expected_token_ready_possible"], 1)
        self.assertEqual(row["expected_phrase_ready_possible"], 0.5)
        self.assertAlmostEqual(row["completed_phrase_only_ms_per_complete"], 56 / 6)
        waits = v.shorter_waits(ledger(), np.zeros(7, int), toy_service())
        self.assertEqual(waits["224"], 0)
        self.assertEqual(waits["320"], 16)
        self.assertEqual(waits["640"], 44)
        self.assertEqual(row["retention"][0]["conditional_credit_ms_per_complete"], 0)
        self.assertEqual(row["retention"][-1]["conditional_credit_ms_per_complete"], 44)
        self.assertEqual(table[-1]["expected_worker_ms"], 0)
        self.assertEqual(table[-1]["launched"], 0)
        self.assertEqual(table[1]["launched"], 4)


class DecisionTest(unittest.TestCase):
    def setUp(self):
        self.initial = v.Snapshot((20, 31, 45), b"history-cue-state")

    def test_reuse_requires_exact_final_authority(self):
        for final, authority, expected in (
            (self.initial, True, "reuse"),
            (self.initial, False, "cancel"),
            (None, True, "cancel"),
            (v.Snapshot((20, 31, 45), b"changed"), True, "cancel"),
            (v.Snapshot((20, 31, 46), b"history-cue-state"), True, "cancel"),
        ):
            job = v.PrivateDraft([1] * 4, 0.5)
            self.assertEqual(job.poll(None, self.initial), "start")
            for _ in range(12):
                self.assertEqual(job.poll(0), "wait")
            self.assertEqual(job.poll(0, final, authorized=authority), expected)
            with self.assertRaises(ValueError):
                job.poll(0, final, authorized=True)

    def test_abort_wins_at_decision_and_confirmation(self):
        for index in (3, 13):
            job = v.PrivateDraft([0, 1, 1, 1], 0.9)
            self.assertEqual(job.poll(None, self.initial), "wait")
            for frame in range(1, index):
                self.assertEqual(job.poll(0, self.initial), "start" if frame == 3 else "wait")
            self.assertEqual(
                job.poll(v.ON, self.initial, authorized=True), "cancel" if index == 13 else "skip"
            )

    def test_private_correction_and_clip_end_invalidate_work(self):
        job = v.PrivateDraft([1] * 4, 0.2)
        job.poll(None, self.initial)
        self.assertEqual(job.poll(0, v.Snapshot((31,), b"same")), "cancel")
        with self.assertRaises(ValueError):
            job.cancel()
        job = v.PrivateDraft([1] * 4, 0.2)
        self.assertEqual(job.poll(None, None), "wait")
        self.assertEqual(job.cancel(), "skip")
        with self.assertRaises(ValueError):
            v.Snapshot((0,), b"")
        with self.assertRaises(ValueError):
            v.Snapshot([], b"x")

    def test_stopping_scores_reproduce_exhaustive_best_time(self):
        rng = np.random.default_rng(71)
        amount = rng.uniform(0.0, 1, (30, 1))
        gain = amount * np.array([410, 320, 224, 128])
        work = np.cumsum(rng.uniform(10, 90, gain.shape), axis=1)[:, ::-1] + gain
        cancel = np.sort(rng.uniform(0, 1, gain.shape), axis=1)[:, ::-1]
        priorities = v.priorities((gain, work, cancel), 416, True)
        for threshold in (0.05, 0.2, 0.4, 0.9):
            reward = gain - threshold * (work + 416 * cancel)
            target = np.column_stack([reward, np.zeros(len(reward))]).argmax(axis=1)
            actual = np.column_stack([priorities >= threshold, np.ones(len(reward), bool)]).argmax(axis=1)
            np.testing.assert_array_equal(actual, target)


class BudgetTest(unittest.TestCase):
    def test_ties_and_later_improvements_match_brute_force(self):
        tape, service = ledger(), toy_service()
        scores = np.random.default_rng(129).integers(0, 7, (7, 4)).astype(float)
        scores[0] = [0, 2, 3, 4]
        scores[1, 1:] = v.DENIED
        path = v.Frontier.build(scores, tape, service)
        cumulative = path.increments.cumsum(axis=0)[path.edges]
        self.assertTrue((np.diff(cumulative[:, :4], axis=0) >= 0).all())
        for level, tallies in zip(path.levels, cumulative, strict=True):
            stage = tape.choose(scores, level)
            values, _ = v.outcomes(tape, stage, service)
            np.testing.assert_allclose(values.sum(axis=0), tallies)

    def test_partial_tie_interpolation_and_joint_cap(self):
        tape, service = ledger(), toy_service()
        scores = np.ones((7, 4))
        path = v.Frontier.build(scores, tape, service)
        quotas = np.array([[510, 1.2, 0.8], [4000, 4, 1]])
        values = path.interpolate(np.ones((2, 2)), quotas)
        self.assertAlmostEqual(values[0, 0, 1], 510)
        self.assertAlmostEqual(values[0, 1, 2], 1.2)
        self.assertAlmostEqual(values[0, 2, 3], 0.8)
        self.assertTrue((values[0, 3, 1:4] <= quotas[0] + 1e-6).all())
        self.assertEqual(values[1, 3, 4], 7)
        threshold, result = path.operating_point(tape.totals().sum(0))
        self.assertIsNone(threshold)
        self.assertEqual(result.sum(), 0)

    def test_same_resources_without_imputing_unsupported_work(self):
        left = np.array([[[100.0, 150.0, 2.0, 1.0]], [[100.0, 150.0, 6.0, 1.0]]])
        right = np.array([[[90.0, 150.0, 4.0, 2.0]], [[90.0, 150.0, 4.0, 2.0]]])
        random = np.array([[40.0, 150.0, 8.0, 4.0], [40.0, 150.0, 5.0, 4.0]])
        shadow, mix, feasible = v.equalize({"l": left, "r": right}, random)
        np.testing.assert_allclose(shadow["l"][0, 1:3], shadow["r"][0, 1:3])
        self.assertAlmostEqual(mix["l"][0], 1 / 3)
        self.assertEqual(mix["r"][0], 0)
        self.assertEqual(feasible.tolist(), [True, False])
        self.assertTrue(np.isnan(shadow["r"][1]).all())


class ModelTest(unittest.TestCase):
    def test_class_mass_and_interval_activity(self):
        tape = v.Tape(
            np.array([-1] * 4 + [1, 0, -1]),
            np.array([32, 128, 224, 320, 0, 0, 0]),
            np.full(7, 416),
            np.zeros(7, int),
            np.array([1]),
        )
        reward, work, false = v.payoffs(tape, np.arange(7), toy_service())
        np.testing.assert_array_equal(np.diag(work[:4]), [32] * 4)
        np.testing.assert_array_equal(false[:4], np.tri(4))
        np.testing.assert_array_equal(false[4:], [[0] * 4, [1] * 4, [0] * 4])
        np.testing.assert_allclose(reward[4], work[4])
        self.assertFalse(reward[[0, 1, 2, 3, 5, 6]].any())

    def test_no_future_or_amplitude_signal_in_timing(self):
        def features(level):
            levels = np.array([level] * 12 + [0] * 7 + [200] * 5, np.uint8)
            stream = prior.TriggerStream()
            trigger = next(e for x in levels if (e := stream.feed(x)) is not None)
            keys = np.array([[0, trigger.cut_ms]])
            window = m.past_windows(levels[None, :], keys)
            levels[19:] = 0
            np.testing.assert_array_equal(window, m.past_windows(levels[None, :], keys))
            return m.acoustic(trigger.timing[None, :], trigger.strength[None, :], window)

        a, b = features(v.ON), features(200)
        np.testing.assert_array_equal(a["duration"], b["duration"])
        self.assertFalse(np.array_equal(a["envelope"], b["envelope"]))

    def test_multiple_past_ticks_are_distinct_from_final_unit(self):
        ticks = np.random.default_rng(577).normal(size=(2, 30, 320)).astype(np.float32)
        pooled = m.draft.pool(ticks, 1)
        mean, sd, last4, last = np.split(m.units(pooled), 4, axis=1)
        np.testing.assert_allclose(mean, ticks.mean(1))
        np.testing.assert_allclose(sd, ticks.std(1))
        np.testing.assert_allclose(last4, ticks[:, -4:].mean(1) - ticks[:, :-4].mean(1), atol=3e-7)
        np.testing.assert_allclose(last, ticks[:, -1] - ticks[:, -4:-1].mean(1), atol=5e-7)
        with self.assertRaises(ValueError):
            m.units(ticks[:, -1])

    def test_validation_features_cannot_change_training_basis(self):
        rng = np.random.default_rng(123)
        train = np.arange(24)
        matrix = rng.normal(size=(40, 12)).astype(np.float32)
        original = m.Layer.fit(matrix, train, train[::3])
        matrix[24:] = 10000
        changed = m.Layer.fit(matrix, train, train[::3])
        np.testing.assert_array_equal(original.transform(matrix), changed.transform(matrix))
        with self.assertRaises(ValueError):
            m.Layer.fit(matrix, train, np.array([0, 7, 24]))
        with self.assertRaises(ValueError):
            m.feature_path("evaluation", "raw")

    def test_control_and_ordered_have_the_same_number_of_parameters(self):
        self.assertEqual(len(m.design_columns("shuffled")), len(m.design_columns("unit")))
        self.assertEqual(len(m.design_columns("last")), len(m.design_columns("unit")))
        self.assertEqual(m.ARMS["unit"][:-1], m.ARMS["raw"])
        self.assertEqual(m.ARMS["shuffled"][:-1], m.ARMS["raw"])

    def test_streaming_and_vectorized_draft_match_on_mixed_pauses(self):
        tape = ledger()
        rng = np.random.default_rng(71)
        trial = v.Snapshot((9,), b"unchanged")
        for _ in range(10):
            priorities = rng.random((len(tape.grade), v.K))
            threshold = float(rng.random())
            answer = tape.choose(priorities, threshold)
            stages = []
            for s, seen, returned in zip(priorities, tape.seen, tape.resume, strict=True):
                branch = v.PrivateDraft(s, threshold)
                tail = np.zeros(seen // v.FRAME_MS, int)
                if returned:
                    tail[returned // v.FRAME_MS - 1] = v.ON
                stages.append(study.trace_branch(branch, tail, trial)[0])
            np.testing.assert_array_equal(answer, stages)

    def test_bootstrap_threshold_is_rematched_for_each_session_draw(self):
        tape, svc = ledger(), toy_service()
        scores = np.random.default_rng(84).uniform(size=(7, 4))
        path = v.Frontier.build(scores, tape, svc)
        draws = np.array([[2.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
        quotas = np.array([[310.0, 0.25, 0.05]] * 3)
        totals = path.interpolate(draws, quotas)
        np.testing.assert_allclose(totals[:, 0, 1], 310)
        np.testing.assert_allclose(totals[:, 1, 2], 0.25)
        np.testing.assert_allclose(totals[[0, 2], 2, 3], 0.05)
        self.assertEqual(totals[1, 2, 3], 0)
        self.assertTrue((totals[:, 3, 1:4] <= quotas + 1e-8).all())
