import unittest

import numpy as np

from scripts import v6_apply_policy as model
from scripts import v6_apply_policy_data as data


def _parents():
    source = {name: np.zeros(shape) for name, shape in model.base.LAYOUT.items()}
    source["idf"][:] = 1
    source["route"][0, 0] = -1
    source["shared"][0, 0] = 1
    index = model.local._bucket("begin", 1024)
    source["projection"][model.local.WIDTH + 2048 + index, 0] = 1
    primary = model.update.State(source, np.zeros((model.update.WIDTH + 1, len(model.update.GATES))))
    weights = {k: np.zeros((len(model.HEADS), *shape)) for k, shape in model.SHAPES.items()}
    weights["rank"][:, model.STANDING] = 1
    weights["presence"][:, -1] = 1
    return model.State(primary, source, np.zeros(model.local.LAYOUT["rank"]), weights)


def _encoder(unit, bank):
    return np.zeros((3, 3))


def _has(words, subject):
    return f" {subject} " in " " + " ".join(words) + " "


class ReaderTests(unittest.TestCase):
    def test_switches_on_request_and_resolves_one_history_in_isolation(self):
        state = _parents()
        inputs = (("user", "Moss begin. Sea begin."), ("assistant", "Moss"))
        for word, index in (("sea", 1), ("moss", 0)):
            messages = (*inputs, ("user", word))
            result = model.resolve(state, messages, rows=None, encoder=_encoder)
            self.assertEqual(result.index, index)
            self.assertTrue((result.logits > 0).all())
            for p in (0, 0.5, 1):
                self.assertEqual(model.predict(state, messages, p, rows=None, encoder=_encoder), np.float32(result.logits[0]))
        self.assertIsNone(model.resolve(state, (*inputs, ("user", "other")), rows=None, encoder=_encoder).index)

    def test_ties_empty_history_provenance_and_invalid_inputs(self):
        state = _parents()
        blank = model.resolve(state, (("user", "news"),), rows=None, encoder=_encoder)
        self.assertIsNone(blank.index)
        self.assertFalse(blank.logits.any())
        values = np.array([[1, 1], [1, 2], [3, 1], [2, 3]], float)
        self.assertEqual(model.choices(values, np.array([1, 0, 1, -1])).tolist(), [-1, -1, 0, -1])
        with self.assertRaises(ValueError):
            model.resolve(state, (("user", "[scope: secret]"), ("user", "news")), rows=None, encoder=_encoder)
        with self.assertRaises(ValueError):
            model.resolve(state, (("user", "moss"), ("user", "news")), rows=None, encoder=None)
        for invalid in (True, np.nan, -0.5, 1.1, "sad"):
            with self.assertRaises(ValueError):
                model.predict(state, (), invalid, rows=None, encoder=_encoder)
        state.weights["role"][0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            model.validate(state)

    def test_frozen_banks_are_per_sentence_and_query_blind_input_is_invariant(self):
        state = _parents()
        calls = []

        def encoder(unit, bank):
            self.assertEqual(len(set(bank)), 3)
            calls.append((unit, bank))
            return np.full((3, 3), 0.8 if "blue" in unit else 0.4)

        sentences = (("a", "stone"), ("two", "trees"))
        matrices = []
        for request in (("blue", "stone"), ("trees",)):
            view = model.evidence(state.p68, state.old_rank, sentences, request, rows=None, encoder=encoder).view
            blocked = model.restrict(view, "no_request")
            self.assertFalse(blocked.match.any())
            self.assertFalse(model.restrict(view, "no_nli").raw[..., model.NLI:].any())
            self.assertFalse(model.restrict(view, "no_topic").match.any())
            self.assertTrue(view.raw[..., model.NLI:].any())
            matrices.append(model.role_inputs(blocked))
        self.assertEqual(len(calls), 12)
        self.assertEqual([bank for _, bank in calls], [model.STATUS, model.POLICY, model.LINK] * 4)
        np.testing.assert_array_equal(*matrices)

    def test_zero_padding_preserves_positive_and_negative_token_competition(self):
        state = _parents()
        view = model.evidence(
            state.p68, state.old_rank, (("stone",), ("trees",)), ("stone",), rows=None, encoder=_encoder,
        ).view
        extended = model.View(
            view.raw, np.pad(view.token, ((0, 0), (0, 4), (0, 0))),
            np.pad(view.match, ((0, 0), (0, 0), (0, 4), (0, 0))), np.pad(view.valid, ((0, 0), (0, 4))),
        )
        outputs = []
        for item in (view, extended):
            span, role = model.auxiliary(item, state.weights["span"][0], state.weights["role"][0])
            outputs.append(model.combine(item, span, role))
        np.testing.assert_array_equal(*outputs)


class InterventionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = data.contrasts()

    def test_every_substitution_has_a_distinct_visible_history_and_two_topic_spans(self):
        self.assertEqual(len(self.rows), 4032)
        self.assertEqual(len({r.sentences for r in self.rows}), 2016)
        for left, right in zip(self.rows[::2], self.rows[1::2], strict=True):
            topics, aliases = data.DOMAINS[left.domain]
            expected = aliases if (left.domain + left.style) % 2 else topics
            carriers = []
            for side, row in enumerate((left, right)):
                self.assertEqual(row.sentences, left.sentences)
                pairs = tuple(zip(row.request, row.salience, strict=True))
                self.assertEqual(" ".join(word for word, mask in pairs if mask), expected[side])
                carriers.append([word for word, mask in pairs if not mask])
            self.assertEqual(*carriers)

    def test_visible_substitution_resolves_each_written_scope(self):
        for i, row in enumerate(self.rows):
            side = i % 2
            names = data.DOMAINS[row.domain][0]
            topic = names[side]
            other = names[1 - side]
            kind = row.kind
            if kind in ("out_of_scope", "facts"):
                self.assertEqual(row.target, -1)
                continue
            chosen = row.sentences[row.target]
            if kind == "global":
                self.assertFalse(any(_has(chosen, name) for name in names))
            else:
                self.assertTrue(_has(chosen, topic))
            conditional = "neutral" in chosen and "sad" in chosen
            neutral_and_sad = {
                "conditional_pair": True, "conditional_fixed": side == 0, "fixed_conditional": side == 1,
                "fixed_pair": False, "shared_replace_left": side == 1, "shared_replace_right": side == 0,
                "separate_replace_left": side == 1, "separate_replace_right": side == 0, "global": False,
                "unrelated": False, "withdrawn": side == 0, "shared_withdrawn": True,
            }[kind]
            self.assertEqual(conditional, neutral_and_sad)
            shared = kind in ("shared_withdrawn", "shared_replace_left", "shared_replace_right") and conditional
            self.assertEqual(_has(chosen, other), shared)
            self.assertEqual(row.roles[row.target][4], conditional)
            self.assertEqual(row.roles[row.target][3], kind == "global")
            self.assertTrue(row.roles[row.target][0] and row.roles[row.target][1])

    def test_scoped_replacements_change_only_the_nominated_request(self):
        for a, b in zip(self.rows[::2], self.rows[1::2], strict=True):
            if "replace" in a.kind:
                replaced = int(a.kind.endswith("right"))
                affected, retained = ((a, b), (b, a))[replaced]
                self.assertNotEqual(affected.target, retained.target)
                self.assertTrue(affected.roles[affected.target][2])
                self.assertFalse(retained.roles[retained.target][2])
            elif a.kind in ("global", "shared_withdrawn"):
                self.assertEqual(a.target, b.target)
