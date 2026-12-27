import unittest
from fractions import Fraction
from itertools import combinations, product

from reasoning_contrast_offer_sensitivity import allocation, fixed_budget, prescribed


class MatchedQuestions(unittest.TestCase):
    def test_incidence_of_named_successes_matches_enumeration(self):
        for size in range(4, 9):
            for n in range(size + 1):
                selections = list(combinations(range(size), n))
                wins = sum(
                    0 in s and 1 in s and 2 not in s and 3 not in s for s in selections
                )
                self.assertEqual(
                    prescribed(size, n, 2, 2), Fraction(wins, len(selections))
                )

    def test_cutoff_does_not_read_answer_labels(self):
        data = [2, 5, 4, 5, 6]
        self.assertEqual(allocation(data, 3), (5, 2, 1))
        self.assertEqual(allocation(data, 0), (2, 1, 0))
        self.assertEqual(allocation(data, 5), (6, 1, 1))

    def test_uniform_and_perfectly_separated_cues(self):
        rows = {}
        for role, doubt in product(["left", "right"], [True, False]):
            rows[1, role, doubt] = (
                4,
                {"adaptive": role if doubt else "recap", "always": role},
            )
        expectation = fixed_budget(rows)["expected"]
        self.assertEqual(expectation["resolved"], 3)
        self.assertEqual(expectation["all_four"], round(1 / 6, 4))
        separated = {key: (2 if key[-1] else 5, v[1]) for key, v in rows.items()}
        prediction = fixed_budget(separated)["expected"]
        self.assertEqual(prediction["all_four"], 1)
        self.assertEqual(prediction["resolved"], 4)
        self.assertEqual(prediction["same_as_ranker_when_eligible"], 4)
