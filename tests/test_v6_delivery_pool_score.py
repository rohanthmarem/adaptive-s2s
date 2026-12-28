import unittest

from scripts import v6_delivery_pool_score as score


class PoolOutcome(unittest.TestCase):
    def test_valid_req_order_and_duplicates(self):
        records = [{"happy": "abc", "sad": "xyz"}, {"happy": "abc", "sad": "xyz"}]
        entries = [{"happy": 1, "sad": 2}, {"happy": 1, "sad": 2}]
        ids = [{"X": "xyz", "Y": "abc"}, {"X": "abc", "Y": "abc"}]
        answers = score.unpack(entries, records, ids)
        self.assertEqual(answers, [{"X": 2, "Y": 1}, {"X": 1, "Y": 1}])
        with self.assertRaises(ValueError):
            score.unpack(entries, records + records, ids)
        with self.assertRaises(ValueError):
            score.unpack(entries, [{"happy": "abc", "sad": "abc"}] * 2, ids)
        with self.assertRaises(ValueError):
            score.unpack(entries, records, [{"X": "abc", "Y": "not a request"}] * 2)
        with self.assertRaises(ValueError):
            score.unpack(entries, records, [{"X": "abc"}, {"Y": "abc"}])

    def test_weight_each_family_evenly(self):
        rows = [{"x": 1}, {"x": 0}, {"x": 0}, {"x": 0}]
        self.assertEqual(score.family_mean(rows, ["A", "A", "A", "B"], "x"), 1 / 6)
        self.assertEqual(score.family_mean(rows, ["A", "B", "B", "B"], "x"), 0.5)
        with self.assertRaises(ValueError):
            score.family_mean(rows, ["A", "B"], "x")
        with self.assertRaises(ValueError):
            score.family_mean([], [], "x")

    def test_screen_needs_every_control_and_reverse_bound(self):
        a = score.ARM
        b = score.CONTROL
        main = {
            k: {"both": {"delta": 0.05, "interval": [0.001, 0.10]}, "free": {"delta": -0.01}}
            for k in (b, score.PITCH, score.SWAP)
        }
        summary = {a: {"joint_reverse": 6}, b: {"joint_reverse": 6}}
        self.assertTrue(score.decision(main, summary)["passed"])
        self.assertFalse(score.decision(main, summary)["production"])
        summary[a]["joint_reverse"] = 7
        self.assertFalse(score.decision(main, summary)["passed"])
        summary[a]["joint_reverse"] = 6
        for k in main:
            main[k]["both"]["interval"][0] = 0
            self.assertFalse(score.decision(main, summary)["passed"])
            main[k]["both"]["interval"][0] = 0.001
        main[b]["both"]["delta"] = 0.049
        self.assertFalse(score.decision(main, summary)["passed"])

    def test_backwards_and_tied_cases(self):
        def record(value):
            return {"scores": value, "tokens": [1, 2]}

        pair = [
            {"teacher_response": "b", "delivery": "happy"},
            {"teacher_response": "a", "delivery": "angry"},
        ]
        base = [record([-1, -1])] * 2
        context = ([2], lambda t: "b", set(), set())
        for prediction, count, reverse in (
            ([[-3, -2], [-2, -3]], 1, 0),
            ([[-1, -2], [-2, -1]], 0, 1),
            ([[-1, -1], [-1, -1]], 0, 0),
        ):
            outputs = [{"X": record(r)} for r in prediction]
            rows, hits = score.grade(outputs, [pair], base, context)
            self.assertEqual(rows["X"][0]["both"], count)
            self.assertEqual(rows["X"][0]["reversed"], reverse)
            self.assertEqual(hits["X"]["happy"]["preferred"], count)
            self.assertEqual(hits["X"]["angry"]["preferred"], count)
            self.assertEqual(hits["X"]["angry"]["rows"], 1)
        outputs[0]["X"] = {"failure": "interrupted"}
        rows, hits = score.grade(outputs, [pair], base, context)
        self.assertEqual(rows["X"][0]["failed"], 1)
        self.assertEqual(hits["X"]["happy"]["preferred"], 0)
