import json
import unittest

import numpy as np

from scripts import policy_sina_readout as reader
from scripts import policy_sina_report as report
from scripts import policy_sina_source as source


def fixture():
    rows = [
        {
            "uid": f"opaque_{i}_{j}",
            "speaker": f"participant_{i}",
            "sentence": 4,
            "style": f"PS-{code}",
            "sicv": i + 1,
            "csif": ("train", "validation", "test")[i],
        }
        for i in range(3) for j, code in enumerate("MSLF")
    ]
    truth = np.tile([-1.0, 0.0, 0.5, 1.0], 3)
    forecasts = {}
    for name in report.SPLITS:
        held = reader.split(rows, name).held
        scores = {arm: np.zeros(4) for arm in reader.ARMS}
        scores["gated"] = truth[held].copy()
        scores["gated_shuffled"] = np.roll(scores["gated"], 1)
        forecasts[name] = {
            "ids": [rows[i]["uid"] for i in held],
            "scores": {key: value.tolist() for key, value in scores.items()},
            "decisions": {key: (value > 0).tolist() for key, value in scores.items()},
            "selection": {arm: {"regression": 0.1, "classification": 0.01} for arm in reader.METHODS},
        }
    reference = {
        family: {"order": order, "positive": [2] * 3, "negative": [2] * 3}
        for family, order in (("SICV", [1, 2, 3]), ("CSIF", ["train", "validation", "test"]))
    }
    return rows, truth, forecasts, reference


class ReportTests(unittest.TestCase):
    def test_strict_view_excludes_pairs_only_and_never_rebuilds_shift(self):
        rows, y, forecasts, reference = fixture()
        result = report.report(rows, y, forecasts, reference, 8)
        for family, n in (("CSIF", 6), ("SICV", 18)):
            view = result[family]
            self.assertEqual(view["pairs"]["methods"]["gated"]["cross_style"]["pairs"], n)
            self.assertEqual(view["strict_pairs"]["methods"]["gated"]["cross_style"]["pairs"], n - 3)
            self.assertEqual(view["omitted_matched_pairs"]["directional"], 3)
            self.assertEqual(view["table"]["gated"]["uar_pct"], 100.0)
            self.assertEqual(view["table"]["gated"]["rmse"], 0.0)
            self.assertTrue(result["population"][family]["matches_table_1"])
        control = result["CSIF"]["strict_pairs"]["methods"]["gated_shuffled"]["cross_style"]
        self.assertEqual(control["correct"], 3)
        self.assertNotIn("opaque_", json.dumps(result, allow_nan=False))
        self.assertNotIn("participant_", json.dumps(result, allow_nan=False))
        reference_rows = report.reference_deltas(result, source.spec()["table_2"])
        self.assertFalse(reference_rows["exact_replication"])
        delta = reference_rows["unadjusted_difference_gated_minus_published"]["CSIF"]
        self.assertAlmostEqual(delta["rmse"][1], -0.571)
        self.assertAlmostEqual(delta["uar_pct"][0], 29.8)

    def test_holding_out_another_fold_keeps_all_csif_pairs(self):
        result = report.report(*fixture(), 0)
        view = result["CSIF"]
        self.assertEqual(view["pairs"], view["strict_pairs"])
        self.assertEqual(view["omitted_matched_pairs"]["cross_style"], 0)
        self.assertEqual(result["SICV"]["fold_mean"]["gated"]["rmse"], 0)

    def test_script_only_control_cannot_distinguish_speakers_in_a_single_outer_fold(self):
        rows, _, forecasts, _ = fixture()
        held = rows[-4:]
        for row in held:
            row["speaker"] = row["uid"]
        record = forecasts["csif"]
        record["scores"]["gated_shuffled"] = record["scores"]["gated"]
        record["decisions"]["gated_shuffled"] = record["decisions"]["gated"]
        report.check(held, record)
        record["scores"]["text"][1] = 1e-15
        with self.assertRaisesRegex(ValueError, "script-only"):
            report.check(held, record)

    def test_incomplete_stale_or_unregistered_results_fail(self):
        for change in ("id", "arm", "shift", "text", "choice"):
            rows, _, forecasts, _ = fixture()
            sample = forecasts["csif"]
            if change == "id":
                sample["ids"].reverse()
            elif change == "arm":
                del sample["decisions"]["late"]
            elif change == "text":
                sample["scores"]["text"][1] = 1.0
            elif change == "choice":
                sample["selection"]["gated"]["classification"] = 2
            else:
                sample["decisions"]["gated_shuffled"][0] = False
            with self.assertRaises(ValueError):
                report.check(rows[-4:], sample)
        with self.assertRaises(ValueError):
            report.report(*fixture(), None)
