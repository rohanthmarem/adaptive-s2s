import itertools
import statistics
import unittest
from random import Random

from scripts.stress_understanding_continuation import (
    Candidates,
    both_orders,
    changed,
    choose,
    preservation,
    randomized,
    shift,
)


class ContinuationTests(unittest.TestCase):
    def test_cue_changes_only_the_replaced_word(self):
        words = ("They", "shipped", "green", "bottles", "today")
        options = ("yet returned blue bottles", "yet returned green cups")
        rule = changed(words, options)
        self.assertEqual(rule, (0, 0, 1, -1, 0))
        self.assertEqual(choose(rule, [1, 255, 194, 20, 140]), 0)
        self.assertEqual(choose(rule, [1, 255, 20, 194, 140]), 1)
        self.assertEqual(choose(changed(words, options[::-1]), [1, 255, 20, 194, 140]), 0)

    def test_evidence_absent_equal_or_unspecified(self):
        for scores in [(None, 25), (78, None), (50, 50), (None, None)]:
            self.assertIsNone(choose((1, -1), scores))
            self.assertEqual(randomized((1, -1), scores), 0.5)
        self.assertIsNone(choose((1, 0), [2, 1]))
        self.assertIsNone(choose((), []))
        for scores in ([1, 0], [1, 256], [True, 5], [1]):
            with self.assertRaises(ValueError):
                choose((1, -1), scores)

    def test_repeat_ambiguity_excludes_unsupported_assignments(self):
        self.assertEqual(list(preservation(("a", "a", "b"), ("a", "b"))), [1, 1, 2])
        self.assertEqual(list(preservation(("a", "b", "a"), ("b", "a"))), [0, 2, 2])
        self.assertEqual(list(preservation(("a", "b"), ("b", "a"))), [1, 1])

    def test_against_bruteforce_subsequences(self):
        sequences = [s for n in range(5) for s in itertools.product("ab", repeat=n)]
        for a, b in itertools.product(sequences, repeat=2):
            for k in range(min(len(a), len(b)), -1, -1):
                targets = set(itertools.combinations(b, k))
                paths = [
                    indices
                    for indices in itertools.combinations(range(len(a)), k)
                    if tuple(a[i] for i in indices) in targets
                ]
                if paths:
                    break
            expected = [
                int(all(i in s for s in paths)) + int(any(i in s for s in paths)) for i in range(len(a))
            ]
            self.assertEqual(list(preservation(a, b)), expected)

    def test_exact_null_counts_ties_missing_data_and_outside_positions(self):
        rng = Random(1054)
        for n in range(2, 7):
            for _ in range(11):
                rule = (1, -1) + tuple(rng.choice((-1, 0, 1)) for _ in range(n - 2))
                values = tuple(rng.choice((None, 12, 45, 88)) for _ in range(n))

                def permuted(p, values=values):
                    it = iter(p)
                    return tuple(next(it) if x is not None else None for x in values)

                scores = []
                for p in itertools.permutations(x for x in values if x is not None):
                    x = choose(rule, permuted(p))
                    scores.append(0.5 if x is None else 1 - x)
                self.assertAlmostEqual(randomized(rule, values), statistics.mean(scores))
        self.assertEqual(shift((9, None, 2, 3)), (3, None, 9, 2))

    def test_dual_order_guards_and_controls(self):
        words = ("I", "found", "two", "notes")
        options = ("yet lost three notes", "yet lost two keys")
        direct = Candidates.derive(words, options, None)
        swapped = Candidates.derive(words, options[::-1], None)
        scores = (42, None, 161, 90)
        other = (42, None, 90, 161)
        choices = both_orders(direct, swapped, scores, (2,), other)
        self.assertEqual(choices["contrast"], 0)
        self.assertEqual(choices["other"], 1)
        self.assertIsNone(choices["neutral"])
        self.assertEqual(choices["randomized"], 0.5)
        with self.assertRaises(ValueError):
            both_orders(direct, direct, scores, (2,), other)
