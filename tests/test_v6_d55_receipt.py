import unittest

from scripts.v6_d55_receipt import project


class ShadowReceipt(unittest.TestCase):
    def setUp(self):
        self.stop = {
            "incomplete": True,
            "review": False,
            "completed": 2,
            "paired": 1,
            "pending": 1,
            "peak": 6140788736,
            "status": {"accepted": 2},
            "private": "discard",
        }
        self.error = {
            "error": "Rejected",
            "status": "stopped",
            "trace": [["decode_d48_lane.py", 103], ["common.py", 24]],
        }
        self.blocks = [(8, 4800000000), (8, 5200000000), (8, 5500000000)]

    def test_only_completion_counts(self):
        result = project(self.blocks, self.stop, self.error, "stock")
        self.assertEqual(
            (result["completed_turns"], result["completed_pairs"]), (26, 13)
        )
        self.assertEqual(result["scheduled_pairs"], 16)
        self.assertEqual(result["interrupted_arm"], "stock")
        self.assertEqual(result["peak_combined_bytes"], self.stop["peak"])
        self.assertFalse(result["review"])
        self.assertFalse(result["measured_speed_claim"])
        self.assertNotIn("discard", str(result))
        self.assertNotIn("status", result)
        self.assertNotIn("trace", result)

    def test_refuses_partial_evidence_mismatch(self):
        for diff in (
            {"pending": 0},
            {"review": True},
            {"incomplete": False},
            {"completed": 4},
            {"paired": 3},
            {"peak": -1},
        ):
            with self.subTest(diff=diff), self.assertRaises(ValueError):
                project(self.blocks, self.stop | diff, self.error, "stock")
        for blocks in (self.blocks[:-1], self.blocks + [(8, 2000)], [(7, 4)] * 3):
            with self.assertRaises(ValueError):
                project(blocks, self.stop, self.error, "stock")

    def test_rejects_another_fault_or_an_unrelated_lane(self):
        for diff in (
            {"error": "TimeoutError"},
            {"trace": [["decode_d48_lane.py", 106]]},
            {"status": "complete"},
        ):
            with self.subTest(diff=diff), self.assertRaises(ValueError):
                project(self.blocks, self.stop, self.error | diff, "stock")
        with self.assertRaises(ValueError):
            project(self.blocks, self.stop, self.error, "unknown")
