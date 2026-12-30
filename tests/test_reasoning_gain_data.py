import unittest

import numpy as np

from scripts.reasoning_gain_data import (
    capture, disjoint, matching_rows, opaque_pairs, ordered_options, unpad, verify_vectors,
)


class Tensor:
    def __init__(self, array):
        self.array = array

    def numpy(self):
        return self.array


class Listener:
    def __init__(self):
        self.parts = []

    def stream(self):
        return self

    def push(self, x):
        self.parts.append(x.copy())

    def scores(self):
        return Tensor(np.tile(np.arange(8, dtype=np.float32), (3, 1)))

    def vector(self):
        return Tensor(np.arange(960, dtype=np.float32).reshape(5, 192))


class DataTests(unittest.TestCase):
    def test_tail_goes_through_once_and_never_appends_a_full_tick(self):
        for n in (1, 1279, 1280, 1281, 2559, 2560):
            model = Listener()
            pcm = np.arange(n, dtype=np.float32) / n
            vector, logits, ticks = capture(model, pcm)
            self.assertEqual(ticks, (n + 1279) // 1280)
            np.testing.assert_array_equal(np.concatenate(model.parts), np.pad(pcm, (0, ticks * 1280 - n)))
            np.testing.assert_array_equal(logits, np.arange(8))
            np.testing.assert_array_equal(vector, np.arange(960))

    def test_full_take_key_no_intensity_fallback(self):
        rows = [
            dict(id="1001_DFA_ANG_" + level, n_ticks=12, path="data/delivery/audio/1001_DFA_ANG_" + level + ".wav")
            for level in ("XX", "HI", "MD")
        ]
        names = [rows[2]["path"], rows[0]["path"]]
        self.assertEqual(matching_rows(rows, names, [12, 12]), [2, 0])
        self.assertRaises(ValueError, matching_rows, rows[:2], names, [12, 12])
        self.assertRaises(ValueError, matching_rows, rows, names, [11, 12])
        self.assertRaises(ValueError, matching_rows, rows + [rows[0]], names, [12, 12])
        self.assertRaises(ValueError, matching_rows, rows, [names[0], names[0]], [12, 12])

    def test_padding_and_target_integrity(self):
        self.assertEqual(unpad([3, 4, 248044]), [3, 4])
        self.assertEqual(unpad([3, 248046, 248044], target=True), [3, 248046])
        for ids in ([248044], [2, 248044, 3], [248070], [True], [3.0]):
            self.assertRaises(ValueError, unpad, ids)
        for ids in ([248046], [3], [1, 248046, 248046]):
            self.assertRaises(ValueError, unpad, ids, target=True)

    def test_repeated_or_crossing_acoustics_rejected(self):
        x = np.eye(2, 960, dtype=np.float32)
        ids = verify_vectors(x)
        self.assertEqual(len(ids), 2)
        self.assertRaises(ValueError, verify_vectors, x[[1, 1]])
        self.assertRaises(ValueError, disjoint, ids, ids[:1])
        disjoint(ids, ["new"])

    def test_stable_blinding_and_option_permutation(self):
        pairs = [(0, 1), (0, 2), (1, 2)]
        rows = opaque_pairs("fixture", pairs)
        self.assertEqual(rows, opaque_pairs("fixture", list(reversed(pairs))))
        self.assertEqual(sorted(tuple(sorted(row["takes"])) for row in rows), pairs)
        self.assertEqual(len({row["id"] for row in rows}), 3)
        options = [[1, 248046], [2, 248046], [3, 248046]]
        order, truth = ordered_options(options, [1, 2])
        self.assertEqual(order, ordered_options(list(reversed(options)), [1, 0])[0])
        self.assertEqual([order[k] for k in truth], options[1:])
        self.assertRaises(ValueError, ordered_options, options * 2, [1, 2])
        self.assertRaises(ValueError, ordered_options, options, [1, 1])
