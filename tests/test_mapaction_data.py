import unittest

from scripts.mapaction_data import bytes_path, divide, rows, score_path, separate


def item(quad, who, number, scene):
    return {"group": f"q{quad}e", "speaker": who, "dialogue": f"q{quad}e{number}", "id": who, "map": scene}


class GroupDesign(unittest.TestCase):
    def setUp(self):
        self.train = [
            item(2, "a", 1, "p"),
            item(6, "b", 1, "p"),
            item(4, "c", 1, "q"),
            item(4, "d", 1, "q"),
            item(8, "e", 1, "q"),
        ]
        self.dev = [item(1, "f", 1, "r")]

    def test_ambiguous_speaker_excludes_both_sides_of_their_dialogue(self):
        keys = {"a": "alias", "b": "other", "c": "alias", "d": "d", "e": "e"}
        self.assertEqual(divide(self.train, 2, keys), ([4], [0, 1]))
        self.assertEqual(divide(self.train, 4, keys), ([1], [2, 3, 4]))
        self.assertEqual(divide(self.train, 0, keys), (list(range(5)), []))

    def test_maps_can_repeat_within_but_never_across_groups(self):
        separate(self.train, self.dev)
        for field in ("speaker", "dialogue", "id", "map", "group"):
            bad = {**self.dev[0], field: self.train[0][field]}
            with self.assertRaises(ValueError):
                separate(self.train, [bad])
        with self.assertRaises(ValueError):
            separate([{**self.train[0], "map": "q"}, *self.train[1:]], self.dev)

    def test_split_and_output_allow_lists(self):
        with self.assertRaises(ValueError):
            rows("test", revealed=True)
        with self.assertRaises(ValueError):
            bytes_path("test", "ticks", 2)
        with self.assertRaises(ValueError):
            score_path("../other", 2)
        with self.assertRaises(ValueError):
            score_path("full", 3)
