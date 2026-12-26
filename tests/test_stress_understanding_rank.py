import math
import unittest

from scripts.stress_understanding import WordNet
from scripts.stress_understanding_rank import FEATURES, Alternates, Ranker, fit
from scripts.stress_understanding_rank_eval import confidence
from scripts.stress_understanding_source import WORK, resource


class RankLearningTests(unittest.TestCase):
    def test_antisymmetric_fitting_without_an_intercept(self):
        left = (1.0,) + (0.0,) * (len(FEATURES) - 2)
        right = tuple(-x for x in left)
        data = []
        for i in range(24):
            case = Alternates((left, right), i * 0.01, "")
            data.extend(((case, (0,), 0.0, 0), (case, (1,), 0.0, 1)))
        ranker = fit(data)
        test = Alternates((left, right), 0.0, "")
        self.assertGreater(ranker.score(test, (0,), 0.0), 0)
        self.assertLess(ranker.score(test, (1,), 0.0), 0)
        self.assertEqual(ranker.score(test, (), 0.0), 0)
        self.assertGreater(ranker.weights[0], 0)
        self.assertTrue(all(math.isfinite(x) for x in ranker.weights))

    def test_unconditional_neutral_guards(self):
        ranker = Ranker((1.0,) * len(FEATURES), 3.0)
        for margin, conflict in ((0.25, "polarity"), (-0.25, "antonym"), (-3.0, ""), (3.1, "")):
            test = Alternates((), margin, conflict)
            self.assertEqual(ranker.score(test, (0,), -20), margin)
        with self.assertRaises(ValueError):
            fit([])

    def test_uncached_prompts_cannot_supply_a_score(self):
        with self.assertRaises(ValueError):
            confidence({}, ("test",), (0,), ("yes", "no"))


@unittest.skipUnless((WORK / "download/english-wordnet-2025.zip").exists(), "Optional dictionary unavailable")
class RankFeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = WordNet(resource("english-wordnet-2025.zip"))

    def test_ordinary_and_opposite_facts(self):
        words = ("The", "shop", "opened")
        for left, right, expected in (
            ("The shop opened", "The shop did not open", "polarity"),
            ("The shop is open", "The shop is closed", "antonym"),
            ("The shop", "The hour", ""),
        ):
            for options in ((left, right), (right, left)):
                rep = Alternates.build(words, options, 0.6, self.db)
                self.assertEqual(rep.conflict, expected)

    def test_candidate_swap_reverses_every_feature(self):
        words = ["Jules", "ordered", "two", "apples", "and", "two", "pears"]
        options = ("Jules placed an order", "Two pears rather than three")
        a = Alternates.build(words, options, 0.55, self.db)
        b = Alternates.build(words, options[::-1], -0.55, self.db)
        for mask in ((1,), (5,), (2, 3), (5, 6)):
            f = a.features(mask, 1.5)
            g = b.features(mask, -1.5)
            self.assertEqual(len(f), len(FEATURES))
            self.assertEqual(f, tuple(-x for x in g))
        self.assertNotEqual(a.features((2,), 0.5), a.features((5,), 0.5))
        with self.assertRaises(ValueError):
            a.features((1, 1), 0.55)
