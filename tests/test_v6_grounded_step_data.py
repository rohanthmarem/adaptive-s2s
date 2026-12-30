import tempfile
import unittest
from collections import Counter, defaultdict
from itertools import product

import numpy as np

from scripts import v6_grounded_step as step
from scripts import v6_grounded_step_data as data
from scripts import v6_grounded_step_encoder as features


def written_signs(sentence, actions):
    text = " ".join(sentence)
    positions = []
    for sign, action in zip((-1, 1), actions, strict=True):
        start = text.find(" ".join(step.local.words(action)))
        if start != -1:
            positions.append((start, sign))
    ordered = [sign for _, sign in sorted(positions)]
    if len(ordered) == 1:
        return (ordered[0],) * 2
    if len(ordered) != 2:
        raise AssertionError("No written action")
    return tuple(ordered if sentence.index("neutral") < sentence.index("sad") else reversed(ordered))


def selected(example):
    words = step.surface.tokens((example.item.history,))
    return tuple(words[j] for j in example.label.path)


class TrainingDataTest(unittest.TestCase):
    def test_all_added_blocks_have_matched_facts_scopes_and_literal_action_signs(self):
        count = clipped = 0
        for d, s, event in product(range(8), range(8), range(6)):
            group = tuple(data.block(d, s, event))
            self.assertEqual(len(group), 10)
            count += len(group)
            confirmed = selected(group[0])
            self.assertIn(" ".join(confirmed[:-1]), data.DOMAINS[d][5:])
            self.assertIn(int(confirmed[-1]), range(100, 700))
            for j, row in enumerate(group):
                layout = step.view(row.item)
                row.label.validate(layout)
                expected = confirmed if j in (0, 2, 3, 4, 5) else ()
                self.assertEqual(selected(row), expected)
                if expected:
                    gaps = len(step.segments(row.label.path, len(layout.words))) > 1
                    self.assertEqual(gaps, event == 4)
                    clipped += int(gaps)
                if j < 2:
                    self.assertEqual(row.item.request, "")
                    self.assertIsNone(row.label.index)
                    self.assertIsNone(row.label.signs)
                elif j in (4, 5, 8, 9):
                    self.assertEqual(row.label.index, -1)
                    self.assertIsNone(row.label.signs)
                else:
                    sentences, _ = step.local.parse(row.item.messages())
                    target = sentences[row.label.index]
                    self.assertIn(data.DOMAINS[d][j % 2], " ".join(target))
                    self.assertEqual(row.label.signs, written_signs(target, data.STYLES[s].acts))
            for i in (2, 4, 6, 8):
                left, right = group[i:i + 2]
                self.assertEqual(left.item.history, right.item.history)
                self.assertNotEqual(left.item.request, right.item.request)
                self.assertEqual(left.label.path, right.label.path)
            for i in (2, 6):
                self.assertNotEqual(group[i].label.index, group[i + 1].label.index)
            self.assertEqual({r.item.request for r in group[2:]}, {group[2].item.request, group[3].item.request})
        self.assertEqual(count, 3840)
        self.assertEqual(clipped, 8 * 8 * 5)

    def test_source_masks_and_stratified_permutation(self):
        rows = data.training()
        self.assertEqual(Counter(r.source for r in rows), data.SOURCES)
        self.assertEqual(len(rows), 9280)
        views = tuple(step.view(r.item) for r in rows)
        permuted, changed = data.permute(rows, views)
        self.assertEqual(data.permute(rows, views), (permuted, changed))
        self.assertGreater(changed, 0)
        self.assertEqual(changed, sum(r.label != y for r, y in zip(rows, permuted, strict=True)))
        original, shuffled = defaultdict(Counter), defaultdict(Counter)
        for r, view, y in zip(rows, views, permuted, strict=True):
            r.label.validate(view)
            y.validate(view)
            bucket = (r.source, len(view.words), view.size, r.label.path is None, r.label.index is None)
            original[bucket][r.label] += 1
            shuffled[bucket][y] += 1
            self.assertEqual(r.label.path is None, y.path is None)
            self.assertEqual(r.label.index is None, y.index is None)
            self.assertEqual(r.label.path is None, r.source in ("P49", "P79"))
            if r.source == "P63":
                self.assertIsNone(r.label.index)
            if r.source == "P79":
                self.assertIsNone(r.label.signs)
        self.assertEqual(original, shuffled)

    def test_reject_missing_or_malformed_labels(self):
        v = step.view(step.Input("Yes. Maybe."))
        for y in (
            data.Label(None, None, None), data.Label((), -1, (-1, 1)),
            data.Label((1, 1), None, None), data.Label(None, 2, None), data.Label(None, 0, (0, 1)),
        ):
            with self.assertRaises(ValueError):
                y.validate(v)


class PackedCacheTest(unittest.TestCase):
    def test_allocation_before_writes_and_exact_pread(self):
        rows = tuple(data.block(0, 0, 1))
        views = tuple(step.view(row.item) for row in rows)

        def fake(v):
            return np.full((len(v.words), 386), len(v.words), np.float16)

        def tokenize(v):
            return features.Pieces(tuple(range(len(v.words) + 2)), (), ())

        report = features.plan(rows, views, tokenize, lambda: None)
        self.assertEqual(report["bytes_on_disk"], sum(len(v.words) * 386 * 2 for v in views))
        self.assertLess(report["estimated_peak"], report["limit_bytes"])
        self.assertEqual(report["sources"]["added"]["fact"], 10)
        self.assertEqual(report["sources"]["added"]["rule"], 8)
        self.assertEqual(report["sources"]["added"]["endpoints"], 4)
        with tempfile.TemporaryFile("w+b") as f:
            features.write(f, views, fake, lambda: None)
            f.flush()
            self.assertEqual(f.tell(), report["bytes_on_disk"])
            disk = features.Packed(f, views)
            for i in (1, 9, 0, 3):
                np.testing.assert_array_equal(disk[i], fake(views[i]))
            f.truncate(f.tell() - 1)
            with self.assertRaises(ValueError):
                features.Packed(f, views)
            with self.assertRaises(ValueError):
                disk[9]
        with self.assertRaises(ValueError):
            features.memory(200, 193, 17)
