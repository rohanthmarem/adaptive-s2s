from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np

from scripts import v6_copy_reply as surface
from scripts import v6_evidence_gate as gate


def records():
    return tuple(
        SimpleNamespace(
            prior=f"{'Saved' if yes else 'Offered'} this Number {i}.",
            topic=f"T{i}",
            selected=(3,) if yes else (),
        )
        for i in range(12)
        for yes in (False, True)
    )


class GateFitTests(TestCase):
    def test_terms_repetition_and_bounds(self):
        self.assertEqual(
            gate.terms("WOW Wow!"), {("wow",), ("!",), ("wow", "wow"), ("wow", "!")}
        )
        for bad in (" ", ("one",), "a" * 4097, 4):
            with self.assertRaises(ValueError):
                gate.terms(bad)

    def test_topic_threshold(self):
        rows = records()
        self.assertNotIn(("saved",), gate.lexicon(rows[:8] * 6))
        self.assertIn(("saved", "this"), gate.lexicon(rows[:10]))
        self.assertNotIn(("number", "9"), gate.lexicon(rows * 5))

    def test_binary_occurrences(self):
        words = (("a",), ("a", "b"), ("a", "a"))
        np.testing.assert_array_equal(
            gate.design(("A a a b", "b"), words), [[1, 1, 1, 1], [1, 0, 0, 0]]
        )

    def test_zero_is_null(self):
        self.assertFalse(gate.Gate((), np.zeros(1)).permits("I have a fact."))
        self.assertTrue(gate.Gate((), np.ones(1)).permits("No evidence."))

    def test_intercept_imbalance(self):
        y = np.arange(16) < 2
        weight, trace = gate.optimize(np.ones((16, 1)), y)
        self.assertEqual(len(trace), 13)
        self.assertAlmostEqual(weight.item(), 0)
        self.assertAlmostEqual(trace[-1], np.log(2.0))

    def test_loss_and_intercept(self):
        y = np.arange(16) < 6
        x = np.column_stack((np.ones(16), y))
        weight, trace = gate.optimize(x, y)
        self.assertTrue(np.all(np.diff(trace) <= 0))
        self.assertLess(trace[-1], 0.3)
        self.assertAlmostEqual(weight[1], -2 * weight[0], places=6)
        self.assertAlmostEqual(
            0.01 * weight[1], 0.5 / (1 + np.exp(weight.sum())), places=6
        )

    def test_bad_design(self):
        y = np.array([True, False])
        for x, b in (
            (np.ones((2, 1)), ~np.zeros(2, bool)),
            (np.ones((2, 1)), y.astype(int)),
            (np.ones((1, 1)), y),
            (np.zeros((2, 1)), y),
            (np.full((2, 2), np.nan), y),
        ):
            with self.assertRaises(ValueError):
                gate.optimize(x, b)

    def test_grouped_unseen_phrases_are_excluded(self):
        examples = records()
        fits, stats = gate.train(examples)
        for i, row in enumerate(examples):
            self.assertEqual(fits["true"].permits(row.prior), bool(i % 2))
        self.assertEqual(stats["held_topics"]["correct"], len(examples))
        self.assertEqual(stats["held_topics"]["fold_sizes"], [6] * 4)
        self.assertNotEqual(
            fits["true"].weights.tolist(), fits["permuted"].weights.tolist()
        )
        self.assertEqual(gate.train(examples)[1], stats)

    def test_roundtrip_and_refuse_corruption(self):
        fits, _ = gate.train(records())
        raw = gate.arrays(fits)
        restored = gate.restore(raw)
        self.assertEqual(fits["true"].vocab, restored["true"].vocab)
        for k in fits:
            np.testing.assert_array_equal(restored[k].weights, fits[k].weights)
        with self.assertRaises(ValueError):
            gate.restore({**raw, "true": raw["true"][:-1]})
        with self.assertRaises(ValueError):
            gate.restore({**raw, "true": raw["true"] * np.nan})


class GateDecodeTests(TestCase):
    def test_veto_happens_before_generation(self):
        k = surface.context(surface.START, "empty")[3]
        decoder = SimpleNamespace(
            vocabulary=(*surface.SPECIAL, "_ask"),
            contexts={k: 0},
            weights=np.array(
                [[1.0, 400.0, 2.0, 3.0, 4.0, 5.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]
            ),
        )
        state = SimpleNamespace(decoder=decoder)
        policy = gate.Gate((), -np.ones(1))
        with mock.patch.object(gate.capture, "forecast", side_effect=AssertionError):
            reply = gate.generate(state, policy, "my 1234", "span", 1)
        self.assertTrue(reply.stopped)
        self.assertEqual(reply.text, "ask")
        self.assertEqual(reply.selected, ())
        self.assertTrue(all(i == -1 for i in reply.sources))
        self.assertEqual(reply.operations, (5, 0))
        self.assertGreater(reply.timings_ns[0], 0)
        self.assertEqual(tuple(sorted(reply.timings_ns)), reply.timings_ns)

    def test_permitted_routes_use_identical_span_and_clocks_include_gate(self):
        policy = gate.Gate((), np.ones(1))
        state = object()
        saved = surface.Reply("hi", True, (1,), (1, 0), (1, -1), (3, 5, 8))
        with mock.patch.object(gate.capture, "forecast", return_value=saved) as call:
            actual = gate.generate(state, policy, "a hi!", "no_lexical", -1)
            call.assert_called_once_with(state, "a hi!", "no_lexical", -1)
        self.assertEqual(gate.capture._trace(saved), gate.capture._trace(actual))
        delay = np.subtract(actual.timings_ns, saved.timings_ns)
        self.assertTrue((delay == delay[0]).all() and delay[0] > 0)

    def test_bad_sign_and_route(self):
        policy = gate.Gate((), -np.ones(1))
        for arm, sign in (
            ("strange", 1),
            ("no_action", 1),
            ("no_copy", 0),
            ("span", True),
        ):
            with self.assertRaises(ValueError):
                gate.generate(None, policy, "a hi!", arm, sign)
