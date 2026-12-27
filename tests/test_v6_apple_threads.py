from unittest import TestCase

from scripts import v6_apple_threads as worker


class ThreadReplay(TestCase):
    def test_confirms_observed_participating_threads(self):
        self.assertEqual(worker.validate_team(2, 2, 2, [(1, 2), (0, 2)]), 2)
        for values in (
            (2, 1, 2, [(0, 1)]),
            (1, 2, 2, [(0, 2), (1, 2)]),
            (2, 2, 2, [(0, 2), (0, 2)]),
            (2, 2, 1, [(0, 1)]),
            (2, 2, 2, [(0, 1), (1, 2)]),
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                worker.validate_team(*values)

    def test_no_selection_by_time_or_reference(self):
        blocks = [
            {
                "index": i,
                "backend": name,
                "rows": [
                    {
                        "reference": True,
                        "first_s": 1 + i,
                        "full_s": 2 + i,
                        "cpu_s": 2 + i,
                        "arm": arm,
                        "key": str(number),
                        "tokens": [3, 4],
                        "one": 3,
                        "limited": False,
                        "text_sha": "unchanged",
                    }
                    for number in range(8)
                    for arm in worker.report.PLAN["cohort"]["controls"]
                ],
                "stamp": {"version": 1},
                "load_s": 1.0,
            }
            for i, name in enumerate(worker.report.BLOCKS)
        ]
        for block in blocks[2:]:
            block["rows"].reverse()
        same = worker.diagnostics(blocks)
        self.assertEqual(same["lost_reference"], [0, 0, 0, 0])
        self.assertEqual(same["all"]["count"], 32)
        blocks[0]["rows"][1]["reference"] = False
        result = worker.diagnostics(blocks)
        self.assertFalse(result["passed"])
        self.assertEqual(result["lost_reference"], [1, 0, 0, 0])
        self.assertEqual(result["all"]["count"], 32)
        self.assertFalse(blocks[0]["rows"][1]["reference"])
        blocks[3]["rows"][0]["key"] = "unknown"
        with self.assertRaises(ValueError):
            worker.diagnostics(blocks)
