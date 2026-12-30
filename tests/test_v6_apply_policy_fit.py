from dataclasses import replace
import unittest

import numpy as np

from scripts import v6_apply_policy as model
from scripts import v6_apply_policy_data as data
from scripts import v6_apply_policy_fit as fit


def _toy():
    rows = []
    for i, row in enumerate(data.contrasts()):
        if row.domain < 3 and row.style < 3 and i % 8 < 2:
            rows.append(row)
    rows.extend([
        data.Example((("red",), ("green",), ("gray",)), (request,), side)
        for side, request in enumerate(("scarlet", "lime"))
    ])
    data.validate(rows)
    n = len(rows)
    labels = fit.Labels(
        np.array([r.domain for r in rows]), np.array([r.style for r in rows]),
        np.array([r.target for r in rows]), np.tile([False, True], (n, 1)),
        np.array([r.roles or ((False,) * model.ROLES,) * 3 for r in rows]),
        np.array([len(r.sentences) for r in rows]),
    )
    rng = np.random.default_rng(79)
    raw = rng.normal(size=(n, 3, model.RAW))
    raw[1::2, :, :model.STANDING] = raw[::2, :, :model.STANDING]
    raw[1::2, :, model.NLI:model.RELATION] = raw[::2, :, model.NLI:model.RELATION]
    raw[:, :, model.INCUMBENT] = [1, 0, 0]
    main = model.View(raw, rng.random((n, 2, model.TOKEN)), rng.random((n, 3, 2, 4)), np.ones((n, 2), bool))
    words = model.View(raw.copy(), main.token.copy(), main.match.copy(), main.valid.copy())
    words.raw[..., model.NLI:] = 0
    words.match[..., 2] = 0
    return rows, main, words, labels


class FoldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.examples = data.contrasts()

    def test_double_exclusion_at_both_levels_and_every_fold_has_aliases(self):
        d = np.array([r.domain for r in self.examples])
        s = np.array([r.style for r in self.examples])
        seen = np.zeros(len(d), int)
        for _, _, train, test in data.folds(d, s, np.ones(len(d), bool)):
            self.assertEqual(int(train.sum()), 1792)
            self.assertEqual(int(test.sum()), 448)
            self.assertEqual(int(((d[test] + s[test]) % 2).sum()), 224)
            seen += test
            for retained, hold in [(train, test), *((a, b) for _, _, a, b in data.folds(d, s, train))]:
                self.assertFalse(set(d[retained]) & set(d[hold]))
                self.assertFalse(set(s[retained]) & set(s[hold]))
                self.assertFalse((retained & test).any())
                train_queries = {self.examples[i].request for i in np.flatnonzero(retained)}
                test_queries = {self.examples[i].request for i in np.flatnonzero(hold)}
                self.assertFalse(train_queries & test_queries)
                train_clauses = {s for i in np.flatnonzero(retained) for s in self.examples[i].sentences}
                test_clauses = {s for i in np.flatnonzero(hold) for s in self.examples[i].sentences}
                self.assertFalse(train_clauses & test_clauses)
                self.assertTrue(np.array_equal(hold[::2], hold[1::2]))
        np.testing.assert_array_equal(seen, np.ones_like(seen))

    def test_neither_outer_labels_nor_removed_cross_cells_can_influence_fitted_heads(self):
        rows, main, lexical, labels = _toy()
        _, _, train, test = next(data.folds(labels.domain, labels.style, np.ones(len(rows), bool)))
        self.assertTrue(train[-1] and not test[-1])
        before, votes, _ = fit.fit_subset(main, lexical, labels, train)
        altered = replace(
            labels, targets=np.where(train, labels.targets, -1),
            salience=labels.salience ^ ~train[:, None], roles=labels.roles ^ ~train[:, None, None],
        )
        after, repeat, _ = fit.fit_subset(main, lexical, altered, train)
        for name in model.SHAPES:
            np.testing.assert_array_equal(before[name], after[name])
        np.testing.assert_array_equal(votes, repeat)

    def test_sibling_supervision_never_reaches_query_blind_inference(self):
        rows, main, lexical, labels = _toy()
        arrays, report = fit.crossfit(rows, main, lexical, labels)
        predictions = arrays["out_of_fold"]
        self.assertEqual(predictions.shape, (len(rows) - 2, len(model.HEADS)))
        j = model.HEADS.index("no_request")
        np.testing.assert_array_equal(predictions[::2, j], predictions[1::2, j])
        self.assertEqual(len(report["folds"]), 9)
        self.assertEqual(sum(item["n"] for item in report["folds"].values()), len(rows) - 2)
        self.assertEqual(report["out_of_fold"]["matched"]["eligible"], 9 * 12 * 2)
        self.assertEqual(set(report["contrasts"]), {"literal", "alias", *data.LAYOUTS})

    def test_duplicate_and_incomplete_examples_fail_before_any_real_feature_call(self):
        with self.assertRaises(ValueError):
            data.validate(self.examples[:2] * 2)
        with self.assertRaises(ValueError):
            data.validate([replace(self.examples[0], salience=()), self.examples[1]])
        with self.assertRaises(ValueError):
            data.validate([self.examples[0], self.examples[3]])
        with self.assertRaises(ValueError):
            fit._separation(self.examples[:2], np.array([True, False]), np.array([False, True]))


class LearnerTests(unittest.TestCase):
    def test_pad_and_shuffle_respect_each_candidate_set(self):
        count = np.array([2, 2, 4, 4, 4, 4, 3, 3])
        target = np.array([1, 0, 3, 2, 0, 0, -1, -1])
        source = np.array([False] * 6 + [True] * 2)
        use = np.ones_like(source)
        shuffled = fit._shuffle(target, source, use, count)
        for size in (2, 3, 4):
            self.assertCountEqual(target[count == size].tolist(), shuffled[count == size].tolist())
        x = np.random.default_rng(515).normal(size=(len(target), 4, model.WIDTH))
        extra = x.copy()
        extra[np.arange(4) >= count[:, None]] = 1e6
        labels = fit.Labels(source.astype(int) - 1, np.zeros_like(count), target, None, None, count)
        for arm in ("matched", "no_contrast", "shuffled_support"):
            a = fit.fit_head(x, labels, use, arm)
            b = fit.fit_head(extra, labels, use, arm)
            for before, after in zip(a, b, strict=True):
                np.testing.assert_array_equal(before, after)
            self.assertTrue((a[-1] < count).all())

    def test_folded_weighted_projection_matches_normal_equations(self):
        x = np.array([[1, 10, 2], [4, 10, 1], [5, 10, 0], [9, 10, 1]], float)
        target = np.array([1, -1, 1, -1])
        mass = np.array([0.4, 0.1, 0.3, 0.2])
        for use_bias in (False, True):
            coef = fit.ridge(x, target, mass, intercept=use_bias)
            center = mass @ x if use_bias else np.zeros(3)
            sd = np.maximum(0.1, np.sqrt(np.sum(mass[:, None] * (x - center) ** 2, axis=0)))
            z = (x - center) / sd
            bias = mass @ target if use_bias else 0
            w = np.diag(mass)
            gram = z.T @ w @ z + 0.04 * np.eye(3)
            expected = z @ np.linalg.solve(gram, z.T @ w @ (target - bias)) + bias
            np.testing.assert_allclose(model.linear(x, coef), expected, atol=1e-10)

    def test_pair_ranking_reverses_with_the_query_despite_the_prior_and_null_is_separate(self):
        x = np.zeros((4, 3, model.WIDTH))
        x[:, 0, model.INCUMBENT] = 1
        x[0, 0, 0], x[1, 1, 0] = 1, 1
        x[:2, :, 1] = 1
        targets = np.array([0, 1, -1, -1])
        mask = np.ones(4, bool)
        sizes = np.full(4, 3)
        rank = fit.ranking(x, targets, mask, mask, "matched", sizes)
        presence = fit.binary(x.max(axis=1), targets >= 0, 0.8)
        predicted = model.choices(*model.score(x, rank, presence))
        np.testing.assert_array_equal(predicted, targets)
        with self.assertRaises(ValueError):
            fit.ranking(x, targets, mask, np.array([True, False, True, True]), "matched", sizes)
