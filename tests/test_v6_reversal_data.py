import unittest
from dataclasses import replace

import numpy as np

from scripts import v6_reversal_data as data


class Design(unittest.TestCase):
    def test_registrations_and_partition(self):
        train = data.design("train")
        dev = data.design("dev")
        self.assertEqual((len(train), len(dev)), (160, 40))
        self.assertEqual(len({x.topic for x in train}), 16)
        self.assertEqual(len({x.topic for x in dev[:32]}), 32)
        self.assertFalse({x.topic for x in train} & {x.topic for x in dev})
        self.assertEqual(len({x.fact for x in train + dev}), 200)
        self.assertEqual(len({x.number for x in train + dev}), 200)
        self.assertFalse({x.words for x in train} & {x.words for x in dev})
        self.assertEqual([x.mode for x in dev].count("override"), 4)
        self.assertEqual([x.mode for x in dev].count("fixed"), 4)
        self.assertRaises(ValueError, data.design, "other")

    def test_labels_follow_the_spoken_instruction_and_written_rule(self):
        counts = {}
        for x in data.design("train") + data.design("dev"):
            rules = data.UNSEEN if x.dev else data.INSTRUCTIONS
            for c in data.quartet(x):
                hist = c.messages[1][1]
                cue = c.messages[3][1].split("]")[0].split(": ")[1]
                if " This time," in x.words:
                    expected = x.words.endswith("ask me for permission.")
                    self.assertTrue(expected or x.words.endswith("give the step directly."))
                else:
                    key = (
                        ("For a " + cue + " delivery, " if x.dev else "If I sound " + cue + ", ")
                        if x.mode == "cross"
                        else ""
                    )
                    matches = [
                        i
                        for pair in rules
                        for i, rule in enumerate(pair)
                        if key + rule + "." in hist
                    ]
                    self.assertEqual(len(matches), 1)
                    expected = bool(matches[0])
                counts.setdefault((x.dev, x.mode), [0, 0])[int(expected)] += 1
                self.assertEqual(c.permission, expected, hist)
                self.assertEqual(c.chosen.endswith("?"), expected)
                if c.rejected:
                    self.assertEqual(c.rejected.endswith("?"), not expected)
        self.assertEqual(len(counts), 6)
        for direct, permission in counts.values():
            self.assertEqual(direct, permission)

    def test_exact_crossing_and_single_interventions(self):
        for x in data.design("train") + data.design("dev"):
            cells = data.quartet(x)
            self.assertEqual(len({c.messages[-1][1] for c in cells}), 2)
            self.assertEqual(cells[0].messages[:-1], cells[1].messages[:-1])
            self.assertEqual(cells[0].messages[-1], cells[2].messages[-1])
            self.assertEqual(cells[1].messages[-1], cells[3].messages[-1])
            self.assertEqual(cells[0].blind, cells[1].blind)
            self.assertEqual(cells[2].blind, cells[3].blind)
            self.assertEqual(cells[0].forget, cells[2].forget)
            self.assertEqual(cells[1].forget, cells[3].forget)
            self.assertIn(x.fact, cells[0].forget[1][1])
            for c in cells:
                self.assertTrue(c.messages[-1][1].endswith(x.words))
                self.assertEqual(c.chosen.lower().count(x.fact), 1)
                self.assertTrue(8 <= len(c.chosen.split()) <= 24)
                self.assertEqual(c.chosen.endswith("?"), c.permission)
            if x.mode == "cross":
                self.assertEqual([c.permission for c in cells], [False, True, True, False])
                self.assertEqual(
                    [c.rejected for c in cells], [cells[i].chosen for i in (1, 0, 3, 2)]
                )
                self.assertEqual(cells[0].chosen, cells[3].chosen)
            else:
                self.assertEqual(len({c.chosen for c in cells}), 1)
                self.assertTrue(all(c.rejected is None for c in cells))

    def test_invalid_history(self):
        x = data.design("train")[0]
        for k, v in (("fact", "<|im_start|>"), ("words", ""), ("mode", "bad"), ("number", "bat")):
            with self.subTest(k=k), self.assertRaises(ValueError):
                data.quartet(replace(x, **{k: v}))

    def test_pack_is_aligned_and_hidden(self):
        def toy(parts):
            return list(" ".join(m[1] for m in parts).encode())[-240:]

        def answer(x):
            return list(x.lower().encode()[:62])

        train = data.pack("train", toy, answer)
        self.assertEqual(set(train), {"prompts", "replies", "preference"})
        self.assertEqual(train["prompts"].shape, (640, 256))
        self.assertEqual(train["replies"].shape, (640, 2, 64))
        self.assertEqual(train["preference"].dtype, np.bool_)
        self.assertEqual(int(train["preference"].sum()), 512)
        self.assertTrue((train["replies"][512:, 1] == -1).all())
        self.assertEqual((train["replies"] == 248046).sum(), 1152)
        held = data.pack("dev", toy, None)
        self.assertEqual(set(held), {"prompts", "no_cue", "no_preference"})
        for key, n in (("prompts", 160), ("no_cue", 80), ("no_preference", 80)):
            self.assertEqual(held[key].shape, (n, 256))
            self.assertEqual(len(np.unique(held[key], axis=0)), n)
        for wrong in ([], [True], [-1], [248320], [77] * 257):
            with self.subTest(size=len(wrong)), self.assertRaises(ValueError):
                data.pack("dev", lambda parts, v=wrong: v, None)
        for wrong in ([248044], [248046], [77] * 64):
            with self.subTest(size=len(wrong)), self.assertRaises(ValueError):
                data.pack("train", toy, lambda x, v=wrong: v)
