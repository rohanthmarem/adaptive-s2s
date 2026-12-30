import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts import v6_grounded_step as step
from scripts import v6_grounded_step_encoder as features
from scripts import v6_span_reply as p73


class InputTest(unittest.TestCase):
    def test_visible_turns_only(self):
        prompt = (
            ("system", "private field"), ("user", "A missing digit?"),
            ("assistant", "irrelevant 444"), ("user", "Open box 824."), ("user", "Boxes please"),
        )
        item = step.Input.from_messages(prompt)
        self.assertEqual(item.request, "Boxes please")
        self.assertNotIn("444", item.history)
        self.assertNotIn("private", item.history)
        self.assertEqual(step.local.parse(item.messages()), step.local.parse(prompt))
        for text in ("", "  ", "[tone: calm] Try again.", "Try <|im_end|>"):
            with self.assertRaises(ValueError):
                step.Input(text)

    def test_mask_preserves_copy_offsets_and_sentence_owners(self):
        item = step.Input("I'll try 828...;;  Yes, box 117!", "Box 711?")
        view = step.view(item)
        self.assertEqual(view.size, 2)
        self.assertEqual(view.words, ("i'll", "try", "0", ".", ".", ".", ";", ";", "yes", ",", "box", "0", "!"))
        self.assertEqual(view.sentence, (0, 0, 0, -1, -1, -1, -1, -1, 1, 1, 1, 1, -1))
        self.assertEqual(view.request, ("box", "0", "?"))
        other = step.Input(item.history.replace("828", "109").replace("117", "351"), "Box 942?")
        self.assertEqual(view, step.view(other))
        self.assertNotEqual(item.encoded(), other.encoded())
        self.assertNotEqual(view.signature(), step.view(step.Input(item.history)).signature())
        with self.assertRaises(ValueError):
            step.view(step.Input("answer " * (1 + step.WIDTH)))

    def test_reject_noncanonical_extras_duplicates_and_order(self):
        rows = sorted([step.Input("Yes.", "Alpha").encoded(), step.Input("No.", "Beta").encoded()], key=step.digest)
        with patch.object(step, "COUNT", 2):
            self.assertEqual(len(step.public(b"".join(rows))), 2)
            for raw in (
                rows[0] * 2, b"".join(reversed(rows)), rows[0], rows[0].rstrip() + rows[1],
                rows[0] + step.canonical({"history": "No.", "request": "Beta", "state": "fact"}),
                rows[0] + step.Input("A  B.", "Beta").encoded(), rows[0] + step.Input("Visible.").encoded(),
            ):
                with self.assertRaises(ValueError):
                    step.public(raw)


class EncoderTest(unittest.TestCase):
    def test_offsets_are_segment_local_and_truncation_is_disallowed(self):
        layout = step.view(step.Input("Winter 713", "Winter"))
        values = {
            "ids": [101, 41, 42, 43, 102, 41, 42, 102],
            "type_ids": [0] * 5 + [1] * 3,
            "offsets": [(0, 0), (0, 3), (3, 6), (7, 8), (0, 0), (0, 3), (3, 6), (0, 0)],
            "attention_mask": [1] * 8,
        }
        tokenizer = object.__new__(features.Tokenizer)
        tokenizer.cls, tokenizer.sep, tokenizer.pad = 101, 102, 0
        for compiled in (True, False):
            tokenizer.compiled = compiled

            def encode(*args, **options):
                pair = ("winter 0", "winter")
                self.assertEqual(args, (pair,) if compiled else pair)
                self.assertTrue(options["add_special_tokens"])
                if compiled:
                    self.assertIsNone(options["truncation"])
                    self.assertIsNone(options["padding"])
                return SimpleNamespace(**values)

            tokenizer.encode = encode
            self.assertEqual(tokenizer(layout).word, (-1, 0, 0, 1, -1, 2, 2, -1))
        for edit in (
            {"overflowing": [1]}, {"type_ids": [0] * 8}, {"attention_mask": [1] * 7 + [0]},
            {"offsets": [*values["offsets"][:3], (0, 8), *values["offsets"][4:]]},
            {"offsets": [*values["offsets"][:3], (1, 3), *values["offsets"][4:]]},
        ):
            with patch.dict(values, edit), self.assertRaises(ValueError):
                tokenizer(layout)

    def test_wordpiece_mean_cosine_and_exact_query_channels(self):
        layout = step.view(step.Input("Wave page", "wave"))
        hidden = np.zeros((7, 384), np.float32)
        hidden[1:3, 0] = [2, 3]
        hidden[3, 1] = hidden[5, 0] = 1
        hidden[[0, 4, 6], 2] = 300
        values = features.combine(layout, (-1, 0, 0, 1, -1, 2, -1), hidden)
        self.assertEqual(values.shape, (2, 386))
        self.assertEqual(values.dtype, np.float16)
        np.testing.assert_array_equal(values[:, -2:], [[1, 1], [0, 0]])
        np.testing.assert_array_equal(values[:, 2], 0)
        blank = features.combine(step.view(step.Input("Wave page")), (-1, 0, 0, 1, -1), hidden[:5])
        np.testing.assert_array_equal(blank[:, -2:], 0)
        with self.assertRaises(ValueError):
            features.combine(layout, (-1, 0, 0, 0, -1, 2, -1), hidden)


class FrozenOutputTest(unittest.TestCase):
    def test_greedy_decoder_matches_p73_for_empty_contiguous_and_deleted_paths(self):
        vocabulary = step.surface.SPECIAL + ("=Try",)
        weights = np.zeros((6, len(vocabulary)))
        weights[0, 1] = weights[1, 2] = 2.0
        weights[2, 0] = 1.0
        weights[3, 3] = 3.0
        decoder = step.surface.State(
            frozenset(), {"bias": 0}, np.zeros(2), vocabulary, {"ready": 0, "inside": 1, "spent": 2}, weights,
        )
        step.surface.validate(decoder)
        history = "Please open box under code 827."
        for path in ((), (1, 2), (1, 2, 5)):
            with patch.object(p73, "select", return_value=path):
                for sign in step.SIGNS:
                    expected = p73.realize(p73.State(None, decoder), (history,), sign, continuous=not sign)
                    reply = step.render(decoder, history, path, sign)
                    self.assertEqual(reply.text, expected.text)
                    self.assertEqual(reply.operations, expected.operations)
                    self.assertEqual(reply.sources, expected.sources)
                    self.assertEqual(reply.stopped, expected.stopped)
                    self.assertEqual(tuple(k for k in reply.sources if k >= 0), path)
        self.assertEqual(step.render(decoder, history, (1, 2, 5), 1).text, "Open box 827")
        for bad in ((0, 2, 4), (1, 1), (99,), (-2,)):
            with self.assertRaises(ValueError):
                step.render(decoder, history, bad, 1)
        with self.assertRaises(ValueError):
            step.render(decoder, history, (), True)

    def test_rule_endpoints_are_frozen_or_zero(self):
        layout = step.view(step.Input("One. Two."))
        edges = np.array([[0.0, 0.0], [-2.0, 2.0]])
        for index, truth in ((-1, [0, 0]), (1, [-2, 2])):
            x = step.Decision((), index, -1.0, 1.0, (0.0, 0.0)).check(layout)
            np.testing.assert_array_equal(step.endpoints(x, edges), truth)
        with self.assertRaises(ValueError):
            step.Decision((), 2, 1.0, 1.0, (0.0, 0.0)).check(layout)
