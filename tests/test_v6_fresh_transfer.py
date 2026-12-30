import unittest
from itertools import product

import numpy as np

from scripts import v6_fresh_transfer as transfer


def example():
    return {
        f"03-01-{voice:02d}-01-{statement:02d}-{rep:02d}-{actor:02d}.wav": {
            "id": f"a{actor}s{statement}r{rep}v{voice}",
            "actor": actor,
            "split": "test"
            if actor in (8, 11, 12, 18, 22)
            else ("validation" if actor in (7, 20, 21) else "train"),
        }
        for actor, rep, statement, voice in product(
            range(1, 25), (1, 2), (1, 2), (1, 4)
        )
    }


class SpeechTransfer(unittest.TestCase):
    def test_roster_keeps_both_takes_for_every_actor(self):
        items = example()
        items["03-01-04-02-01-01-01.wav"] = {"id": "high"}
        grid = transfer.roster(dict(reversed(items.items())))
        self.assertEqual(grid.shape, (24, 2, 2, 2))
        self.assertEqual(grid[21, 0, 1, 0], "a22s2r1v1")
        self.assertEqual(grid[20, 1, 0, 1], "a21s1r2v4")
        self.assertNotIn("high", grid)

    def test_incomplete_and_cross_speaker_pairs_raise(self):
        for update in (None, {"id": "a1s1r1v4"}, {"split": "test"}, {"actor": 3}):
            items = example()
            key = "03-01-01-01-01-01-01.wav"
            if update:
                items[key].update(update)
            else:
                del items[key]
            with self.subTest(update=update), self.assertRaises(ValueError):
                transfer.roster(items)

    def test_blind_join_rejects_duplicates_and_missing_ids(self):
        grid = transfer.roster(example())
        ids = list(grid.ravel())[::-1]
        addresses = transfer.locate(ids, grid)
        np.testing.assert_array_equal(np.array(ids)[addresses], grid)
        for bad in (ids[:-1], ids + [ids[-1]], ids[1:] + ["wrong"]):
            with self.assertRaises(ValueError):
                transfer.locate(bad, grid)

    def test_decide_respects_exact_interpolation_and_no_voice_tie_break(self):
        edges = np.array([[0.3, -1.9], [-0.45, 2.02], [1, -1]], np.float64)
        rnd = np.random.default_rng(571)
        cues = rnd.random((3, 2, 2, 2), dtype=np.float32)
        cues[2, 0, 1] = 0.5
        select = np.array([0, 0, 1])
        out = transfer.decide(edges, select, cues)
        self.assertEqual(out.dtype, np.float32)
        self.assertEqual(out.shape, (3, 2, 3, 2))
        for a, r, p, v in np.ndindex(out.shape):
            prob = float(cues[a, r, select[p], v])
            target = (1 - prob) * edges[p, 0] + prob * edges[p, 1]
            self.assertEqual(out[a, r, p, v], np.float32(target))
        np.testing.assert_array_equal(out[2, 0, 2], [0, 0])
        flipped = transfer.decide(edges, select, cues[..., ::-1])
        np.testing.assert_array_equal(flipped, out[..., ::-1])

    def test_bad_probability_or_unknown_text_cannot_reach_predictions(self):
        edges = np.array([[3.0, -1.0]], np.float64)
        for value in [-1, 1.1, np.nan, np.inf]:
            with self.assertRaises(ValueError):
                transfer.decide(
                    edges, np.array([1]), np.full((1, 2, 2, 2), value, np.float32)
                )
        with self.assertRaises(ValueError):
            transfer.decide(edges, np.array([-1]), np.ones((2, 2, 2, 2), np.float32))
        with self.assertRaises(ValueError):
            transfer.topics([(("user", "Kids are talking by the door."),)])

    def test_cue_assessment_counts_ties_as_errors(self):
        x = np.array([[[[0, 1], [0.5, 0.5]], [[0.4, 0.6], [1, 0]]]], dtype=np.float32)
        results, means = transfer.acoustic(x)
        self.assertEqual(results["both"]["hits"], 2)
        self.assertEqual(results["ordered"]["hits"], 2)
        self.assertAlmostEqual(results["brier"], (0.5 + 0.32 + 2) / 8)
        self.assertEqual(results["accuracy"]["hits"], 4)
        np.testing.assert_array_equal(means, [0.5])

    def test_actor_difference_preserves_perfect_pairing(self):
        a = np.arange(24, dtype=float) / 48
        paired = transfer.difference(a + 0.5, a)
        np.testing.assert_allclose(paired["interval"], [0.5, 0.5])
        self.assertAlmostEqual(paired["gain"], 0.5)
        self.assertEqual(paired["positive"], 24)
        with self.assertRaises(ValueError):
            transfer.difference(a, a[:10])
