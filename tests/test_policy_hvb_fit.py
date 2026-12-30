import unittest
from dataclasses import replace

import numpy as np

from scripts import policy_hvb_fit as fit


def dataset(size, shift=0):
    questions = []
    for i in range(size):
        flag = i % 2
        j = shift + i
        questions.append(fit.Query(
            token=f"query{j}", issue=f"issue{j}", caller=f"person{shift}-{i // 4}",
            agent=f"helper{shift}-{i % 5}", source="train",
            current=("very well", "Quite well!")[i % 2], previous="did that work",
            history=(("caller", "all done"), ("agent", "did that work")),
            duration=500 + flag * 140, gap=100, elapsed=i * 200, count=2,
            previous_ms=570, previous_gap=100, recent_ms=600,
        ))
    g = np.random.default_rng(3501 + shift)
    values = {"small": g.normal(size=(size, 660)).astype("<f4"),
              "large": g.normal(size=(size, 8192)).astype("<f4")}
    return questions, values, np.arange(size) % 2


class Fit(unittest.TestCase):
    def test_intercept_unpenalized_and_calls_equal(self):
        questions, _, _ = dataset(6)
        identical = [replace(x, issue="repeat") for x in questions[:4]] + questions[4:]
        weights = fit.issue_weights(identical)
        np.testing.assert_allclose(weights, [.5, .5, .5, .5, 2, 2])
        y = np.array([1., 1., 1., 1., 0., 0.])
        kernel = np.ones((6, 6))
        fitted = fit.solve(kernel, y, weights, lambda: None)
        np.testing.assert_allclose(fit.response(kernel, fitted), np.full(6, 1 / 3), atol=1e-8)
        self.assertAlmostEqual(sum(fitted["alpha"]), 0., places=8)

    def test_map_solution_satisfies_first_order_conditions(self):
        x = np.array([[1, 2], [-2, 0], [3, 1], [4, 0], [-1, 1]], dtype=float)
        k = x @ x.T
        w = np.array([1., 2., .5, .5, 1.])
        y = np.array([0., 0., 1., 1., 1.])
        model = fit.solve(k, y, w, lambda: None)
        residual = (fit.response(k, model) - y) * w
        np.testing.assert_allclose(model["alpha"], -residual, atol=1e-7)
        self.assertAlmostEqual(sum(residual), 0., places=7)
        self.assertLess(fit.response(k, model)[1], fit.response(k, model)[3])

    def test_train_only_vocabulary_scaling_and_no_held_normalization(self):
        train = ["green tree", "an elm", "a tree"]
        first = fit.lexical(train, ["green tree"])
        extra = fit.lexical(train, ["green tree", "an elm", "novel unseen words"])
        np.testing.assert_allclose(first, extra[:1])
        self.assertGreater(first[0, 0], first[0, 2])
        self.assertAlmostEqual(first[0, 0], 1.)
        self.assertEqual(fit.lexical(["", ""], ["anything"]).tolist(), [[0., 0.]])
        x = np.array([[2., 1.], [8., 1.], [0., 1.]])
        y = np.array([[6., 10000.], [300000., -120.]])
        np.testing.assert_allclose(fit.dense(x, y[:1]), fit.dense(x, y)[:1])

    def test_pairs_are_nonoverlapping_exact_words_same_actor_different_issue(self):
        questions, _, _ = dataset(8)
        common = replace(questions[0], current="well, OK", duration=515)
        others = [
            replace(common, token="case", current=" WELL ok! ", issue="different", duration=765),
            replace(common, token="far", issue="issue-2", duration=766),
            replace(common, token="other", issue="issue-3", caller="someone-else"),
            replace(common, token="same", duration=514),
            replace(common, token="diff", issue="issue-4", current="no thank you"),
        ]
        self.assertEqual(fit.match([common, *others[:1]]), [(0, 1)])
        for case in others[1:]:
            self.assertEqual(fit.match([common, case]), [])
        self.assertEqual(fit.match([replace(common, current=""), replace(others[0], current="?")]), [])
        pairs = fit.match(questions)
        self.assertEqual(len(pairs), 4)
        self.assertEqual(len({i for p in pairs for i in p}), 8)
        overlap = [replace(q, issue=str(i // 3)) for i, q in enumerate(questions)]
        shuffled = fit.permutation(overlap)
        self.assertEqual(sorted(shuffled), list(range(8)))
        for i, j in enumerate(shuffled):
            self.assertNotEqual(overlap[i].issue, overlap[j].issue)
        with self.assertRaises(ValueError):
            fit.permutation([replace(q, issue="one") for q in questions])

    def test_evaluation_only_audio_swaps_and_no_holdout_fit(self):
        train, x, truth = dataset(20)
        held, y, _ = dataset(8, 100)
        model = fit.train(train, x, list(truth), lambda: None)
        result = fit.forecast(train, x, held, y, model, lambda: None)
        self.assertEqual(set(result["arms"]), set(fit.ARMS))
        self.assertEqual(len(result["pairs"]), 4)
        swap = np.arange(len(held))
        for i, j in result["pairs"]:
            swap[i], swap[j] = j, i
        replaced = {"small": y["small"], "large": y["large"][swap]}
        control = fit.forecast(train, x, held, replaced, model, lambda: None)
        np.testing.assert_allclose(result["arms"]["swap"], control["arms"]["full"], atol=1e-13)
        for arm in ("prior", "current", "history_only", "lexical", "timed", "prosody", "small"):
            self.assertEqual(result["arms"][arm], control["arms"][arm])
        other = [held[0]] + [replace(q, previous="changed", current="different") for q in held[1:]]
        shifted = fit.forecast(train, x, other, y, model, lambda: None)
        for arm in set(fit.ARMS) - {"shuffled", "swap"}:
            self.assertAlmostEqual(result["arms"][arm][0], shifted["arms"][arm][0], places=12)
        self.assertEqual(model, fit.train(train, x, list(truth), lambda: None))

    def test_fit_excludes_invalid_references_and_rejects_role_overlap(self):
        train, x, truth = dataset(10)
        held, y, _ = dataset(8, 100)
        model = fit.train(train, x, [None, *truth[1:]], lambda: None)
        self.assertEqual(model["selected"], list(range(1, 10)))
        held[1] = replace(held[1], agent=train[1].caller)
        with self.assertRaises(ValueError):
            fit.forecast(train, x, held, y, model, lambda: None)
        with self.assertRaises(ValueError):
            fit.train(train, x, [None] * 10, lambda: None)


if __name__ == "__main__":
    unittest.main()
