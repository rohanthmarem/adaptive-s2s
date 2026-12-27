import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from reasoning_gap_chart import LABELS, VIEWS, generate, payload


class ChartTests(unittest.TestCase):
    def test_only_aggregate_complete_sweeps_and_matched_reference(self):
        record = {
            "coverage": {"handover": {"gaps": 10}, "idle": {"gaps": 5}},
            "teams": [0] * 5,
            "meetings": 20,
            "triggers": 11,
            "recording_us": 300,
            "fixed_ms": [224, 608],
            "weights": [1, 2, 3],
            "candidate": "small_cue",
            "selected": {},
            "operating_points": {"small_cue": {"delay_ms": {"matched": {}}}},
        }
        units = ["harm_per_hour", "delay_ms", "idle_ms", *list(VIEWS)[1:]]
        values = {
            arm: [[0] * len(units) for _ in range(2 if arm == "fixed" else 3)]
            for arm in LABELS
        }
        source = {"units": units, "team_mean": values}
        shared = {
            k: {
                "matched_vs_original": dict(
                    item["matched"],
                    fixed={"gain": 3, "paired95_feasible": [1, 5], "infeasible": 2},
                )
            }
            for k, item in record["operating_points"]["small_cue"].items()
        }
        extra = {
            "primary": source,
            "secondary": source,
            "secondary_comparisons": shared,
        }
        result = payload(record, record, extra)
        self.assertEqual(set(result["sets"]["primary"]["data"]), set(LABELS))
        self.assertEqual(
            result["sets"]["secondary"]["matched"]["delay_ms"]["fixed"], [3, [1, 5], 2]
        )
        self.assertNotIn("reference", result)
        text = generate(result)
        self.assertNotIn("__DATA__", text)
        self.assertNotIn("<script src=", text)
        self.assertNotIn("https://", text)
        self.assertNotIn("http://", text)
        self.assertNotIn("recording_us", text)
        values["vad"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            payload(record, record, extra)
