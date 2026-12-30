from __future__ import annotations

import unittest
from contextlib import contextmanager
from types import SimpleNamespace

from scripts.decode_d49_results import COSTS, ORDER
from scripts.decode_d56.clocks import Tap, graph_cost, measured, project
from scripts.decode_d56.screen import assess


def spans():
    steps = [[i * 100, i * 100 + 60] for i in range(1, 70)]
    marks = [[44 if i == 0 else 1, a + 4, a + 12, a + 32] for i, (a, _) in enumerate(steps)]
    return marks, steps, 3470


class SynchronousTest(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.log = []
        self.actual = SimpleNamespace(int32=object(), array=self.array, eval=self.evaluate)
        self.tap = Tap(self.actual, self.log, now=iter([11, 23, 37, 48, 54, 101]).__next__)

    def array(self, ids, dtype):
        self.calls.append(("array", ids, dtype))
        return ids

    def evaluate(self, choice, valid):
        self.calls.append(("eval", choice, valid))

    def test_delegates_once_without_copying_inputs_or_retaining_ids(self):
        ids = [[47, 81]]
        self.assertIs(self.tap.array(ids, dtype=self.tap.int32), ids)
        self.tap.eval(92, True)
        self.assertEqual(self.calls, [("array", ids, self.actual.int32), ("eval", 92, True)])
        self.assertEqual(self.log, [[2, 11, 23, 37]])

    def test_no_new_evaluation_or_token_on_failure(self):
        def fail(*args):
            raise ArithmeticError

        self.actual.eval = fail
        self.tap.array([[40]], dtype=self.tap.int32)
        with self.assertRaises(ArithmeticError):
            self.tap.eval(91, False)
        self.assertEqual(len(self.calls), 1)
        self.assertNotEqual(len(self.log[0]), 4)

    def test_ungrounded_eval_is_rejected_before_execution(self):
        with self.assertRaises(ValueError):
            self.tap.eval(4, True)
        self.assertFalse(self.calls)

    def test_overlapping_arrays_are_rejected(self):
        self.tap.array([[4]], dtype=self.tap.int32)
        with self.assertRaises(ValueError):
            self.tap.array([[5]], dtype=self.tap.int32)
        self.assertEqual(len(self.calls), 1)

    def test_second_eval_is_rejected(self):
        self.tap.array([[4]], dtype=self.tap.int32)
        self.tap.eval(24, True)
        with self.assertRaises(ValueError):
            self.tap.eval(24, True)
        self.assertEqual(len(self.calls), 2)

    def test_guard_against_accidental_lookahead(self):
        self.actual.async_eval = lambda *args: self.fail("device lookahead")
        with self.assertRaises(ValueError):
            self.tap.async_eval(5)

    def test_real_stream_feedback_stop_and_cache_disposal_with_fake_backend(self):
        import numpy as np

        from inkling_duplex.tone_attention_apple import AttentionGenerator, _Lease
        from scripts.decode_d47 import FreshStreams

        evaluated, seen, cleared, leases = [], [], [], []
        backend = SimpleNamespace(array=np.array, int32=np.int32, argmax=np.argmax, all=np.all, isfinite=np.isfinite,
                                  eval=lambda choice, valid: evaluated.append((choice.item(), valid.item())))
        cache = [None] * 24

        def advance(ids, state, embeddings):
            self.assertIs(state, cache)
            self.assertIsNone(embeddings)
            seen.append(ids.tolist())
            return np.eye(5, dtype=np.float32)[[3, 4, 0][len(seen) - 1]]

        decoder = SimpleNamespace(text=SimpleNamespace(make_cache=lambda: cache), advance=advance)
        owner = SimpleNamespace(_mx=backend, _generation=object(), _decoder=decoder, _current=None,
                                _mode="disabled", vocab=5, invalidate=lambda: cleared.append(True))

        def lease(code):
            leases.append(_Lease(owner, code))
            return leases[-1]

        owner.lease = lease
        owner.stream = lambda *args: AttentionGenerator.stream(owner, *args)
        streams = FreshStreams(owner)
        with measured(streams, self.log).stream([1, 2], 0, {0}, 12) as stream:
            events = list(stream)
        self.assertEqual(seen, [[[1, 2]], [[3]], [[4]]])
        self.assertEqual(evaluated, [(3, True), (4, True), (0, True)])
        self.assertEqual([event.finish_reason for event in events], [None, None, "stop"])
        self.assertEqual([r[0] for r in self.log], [2, 1, 1])
        self.assertEqual((cleared, cache, streams.released), ([True], [], 1))
        self.assertIs(leases[0]._mx, backend)
        self.assertIsNone(leases[0]._decoder)

    def test_lease_is_restored_before_release_on_error(self):
        lease = SimpleNamespace(_mx=self.actual)
        stream = SimpleNamespace(_generator=lease)
        closed = []

        @contextmanager
        def native(*args):
            try:
                yield stream
            finally:
                closed.append(lease._mx)

        with self.assertRaises(ArithmeticError):
            with measured(SimpleNamespace(stream=native), self.log).stream([14], 1, {10}, 192) as current:
                self.assertIs(current, stream)
                self.assertIsInstance(lease._mx, Tap)
                raise ArithmeticError
        self.assertEqual(closed, [self.actual])


class ClockTest(unittest.TestCase):
    def test_exact_credit_and_no_prefill_or_readback_credit(self):
        result = graph_cost(*spans())
        self.assertEqual(result["build_ns"], [8] * 69)
        self.assertEqual(result["eval_ns"], [20] * 69)
        self.assertEqual(result["edge_ns"], [0] + [8] * 68)
        self.assertEqual(result["head_credit_ns"], 264)
        self.assertEqual(result["decision_credit_ns"], 544)

    def test_short_preceding_eval_limits_one_edge(self):
        marks, steps, offer = spans()
        marks[0][3] = marks[0][2] + 2
        marks[1][2] += 5
        cost = graph_cost(marks, steps, offer)
        self.assertEqual(cost["edge_ns"][1:3], [2, 8])
        self.assertEqual(cost["head_credit_ns"], 258)

    def test_first_post_offer_build_cannot_advance_offer(self):
        marks, steps, offer = spans()
        marks[34][2] += 8
        cost = graph_cost(marks, steps, offer)
        self.assertEqual(cost["head_credit_ns"], 264)
        self.assertEqual(cost["decision_credit_ns"], 552)

    def test_rejects_missing_duplicate_or_cross_step_clocks(self):
        for change in (lambda r: r.pop(), lambda r: r.append(r[0]), lambda r: r.reverse(),
                       lambda r: r[8].pop(), lambda r: r[2].__setitem__(3, 361),
                       lambda r: r[1].__setitem__(2, 203), lambda r: r[0].__setitem__(0, 1),
                       lambda r: r[1].__setitem__(0, True), lambda r: r[1].__setitem__(0, 2),
                       lambda r: r[3].__setitem__(3, 421.0)):
            marks, steps, offer = spans()
            change(marks)
            with self.subTest(value=marks[:3]), self.assertRaises(ValueError):
                graph_cost(marks, steps, offer)

    def test_offer_must_be_between_pulls_34_and_35(self):
        marks, steps, _ = spans()
        for offer in (3459, 3501, True):
            with self.subTest(offer=offer), self.assertRaises(ValueError):
                graph_cost(marks, steps, offer)

    def test_postprocessing_and_eof_to_request_do_not_disappear(self):
        ns = dict(request_to_private_pcm=8700, request_to_decision=7100,
                  request_to_ready=8810, end_to_ready=9730)
        self.assertEqual(project(ns, graph_cost(*spans())), 9466)

    def test_approval_can_still_bind_or_switch_to_private_audio(self):
        ns = dict(request_to_private_pcm=7500, request_to_decision=7600,
                  request_to_ready=7710, end_to_ready=8000)
        self.assertEqual(project(ns, graph_cost(*spans())), 7636)
        ns["request_to_private_pcm"] = 7000
        self.assertEqual(project(ns, graph_cost(*spans())), 7456)

    def test_invalid_release_is_not_a_speedup(self):
        ns = dict(request_to_private_pcm=7500, request_to_decision=7600,
                  request_to_ready=7599, end_to_ready=8000)
        with self.assertRaises(ValueError):
            project(ns, graph_cost(*spans()))


def fixture_rows():
    rows = []
    for i, variant in enumerate(ORDER):
        control = variant == "control"
        ns = dict.fromkeys(COSTS, 100)
        ns.update(end_to_ready=1_680_000_000 if control else 1_550_000_000,
                  ideal_end_to_ready=1_000_000_000 if control else 1_480_000_000,
                  end_to_last_release=2_500_000_000, projected_stall=0)
        counts = dict(peak_inflight=3, peak_scratch_bytes=0, discarded_frames=0, false_previews=0,
                      discarded_jobs=0, dropped_jobs=0)
        rows.append(dict(index=i, variant=variant, ns=ns, counts=counts))
    return rows


class DecisionTest(unittest.TestCase):
    def test_projects_only_candidate_and_retains_actual_failure(self):
        result = assess(fixture_rows())
        self.assertEqual(result["paired_ready_median_ns"], -130_000_000)
        self.assertFalse(result["timing_screen"])
        self.assertFalse(result["actual"]["passed"])
        self.assertEqual(result["optimistic"]["deltas_ns"], [-200_000_000] * 4)
        self.assertEqual([p["tiles_minus_control_ns"]["ideal_end_to_ready"] for p in result["paired"]],
                         result["optimistic"]["deltas_ns"])
        self.assertTrue(result["optimistic"]["passed"])
        self.assertEqual(result["decision"], "requires_separate_registration")
        self.assertFalse(result["authorized"])

    def test_contemporary_reference_no_borrowing_or_cold_pooling(self):
        rows = fixture_rows()
        rows[0]["ns"]["end_to_ready"] = 9_000_000_000
        for r in rows[1:]:
            if r["variant"] == "control":
                r["ns"]["end_to_ready"] -= 1
        result = assess(rows)
        self.assertEqual(result["optimistic"]["median_ns"], -199_999_999)
        self.assertEqual(result["decision"], "structural_veto")
        self.assertEqual(result["first"]["ns"]["end_to_ready"], 9_000_000_000)

    def test_absolute_and_paired_thresholds_are_independent(self):
        rows = fixture_rows()
        for row in rows[1:]:
            row["ns"]["end_to_ready"] += 10_000_000
            row["ns"]["ideal_end_to_ready"] += 10_000_000
        result = assess(rows)
        self.assertEqual(result["decision"], "structural_veto")
        self.assertEqual(result["optimistic"]["failed"], ["absolute"])

    def test_one_tail_regression_is_preserved(self):
        rows = fixture_rows()
        rows[2]["ns"]["end_to_ready"] = 1_700_000_000
        rows[2]["ns"]["ideal_end_to_ready"] = 1_681_000_000
        result = assess(rows)
        self.assertEqual(result["actual"]["worst_ns"], 20_000_000)
        self.assertEqual(result["optimistic"]["worst_ns"], 1_000_000)
        self.assertIn("all_earlier", result["optimistic"]["failed"])
        self.assertEqual(len(result["paired"]), 4)
        self.assertEqual(result["decision"], "guard_veto")

    def test_cpu_limits_use_warm_sums_and_no_projection_discount(self):
        rows = fixture_rows()
        rows[2]["ns"].update(request_cpu=200, turn_cpu=140)
        self.assertTrue(assess(rows)["optimistic"]["passed"])
        rows[2]["ns"].update(request_cpu=201, turn_cpu=141)
        result = assess(rows)
        self.assertEqual(result["optimistic"]["failed"], ["request_cpu", "turn_cpu"])
        self.assertEqual(result["decision"], "guard_veto")

    def test_stall_and_last_release_never_inherit_head_credit(self):
        rows = fixture_rows()
        rows[8]["ns"]["end_to_last_release"] += 80_000_000
        self.assertTrue(assess(rows)["optimistic"]["passed"])
        rows[8]["ns"]["end_to_last_release"] += 1
        rows[7]["ns"]["projected_stall"] = 1
        self.assertEqual(assess(rows)["optimistic"]["failed"], ["last_release", "stall"])

    def test_dropped_or_discarded_work_invalidates_comparison(self):
        for name in ("discarded_frames", "dropped_jobs", "false_previews", "discarded_jobs"):
            rows = fixture_rows()
            rows[0]["counts"][name] = 1
            with self.subTest(name=name), self.assertRaises(ValueError):
                assess(rows)

    def test_reordered_turns_are_not_salvaged(self):
        rows = fixture_rows()
        rows[1], rows[4] = rows[4], rows[1]
        with self.assertRaises(ValueError):
            assess(rows)
