import copy
import unittest

import numpy as np

from scripts import run_v6_tone_fusion as job
from scripts import v6_tone_fusion_report as report


class Audit(unittest.TestCase):
    def setUp(self):
        self.head = {"hardware": {"requested": "T4"}, "design": "cfg"}
        self.record = {
            "job": "id",
            "study": job.STUDY,
            "hardware": self.head["hardware"],
            "source": "head",
            "plan": "cfg",
            "model_sha": job.MODEL,
            "unchanged": True,
            "transformers": job.VERSION,
            "device": "Tesla T4",
            "torch": "2",
            "seconds": 4.5,
            "peak_bytes": 17,
            "outputs": {k: "xx" for k in report.ARTIFACTS},
            "validation": {
                "times": {"generated": 3, "token_logp": 1},
                "tokens": 32,
                "replay": True,
            },
        }
        self.answers = np.array([[[3, 8, -1], [6, 9, 8], [4, 8, -1], [2, 8, -1]]])
        self.support = np.array([4, 6, 7])
        self.logs = {name: np.zeros((1, 4, 4, 3), np.float32) for name in job.OUTPUTS}
        self.outputs = {name: self.answers.copy() for name in job.OUTPUTS}
        self.prior = (
            self.answers.copy(),
            {"context": self.logs["p40"].copy()},
            {"context": self.answers.copy()},
        )

    def proof(self):
        report.proof(self.record, "id", self.head, "head", 32)

    def drift(self):
        return report.drift(
            self.answers, self.logs, self.outputs, self.prior, self.support, [8, 10]
        )

    def test_time_and_frozen(self):
        self.proof()
        valid = copy.deepcopy(self.record)
        for field, bad in (
            ("seconds", 3),
            ("seconds", float("inf")),
            ("seconds", float("nan")),
            ("unchanged", 1),
            ("model_sha", "wrong"),
            ("outputs", {}),
            ("peak_bytes", 0),
            ("device", "CPU"),
            ("source", "other"),
        ):
            self.record = valid | {field: bad}
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.proof()
        self.record = valid
        self.record["validation"]["replay"] = False
        with self.assertRaises(ValueError):
            self.proof()

    def test_fixed_history(self):
        for key in ("fusion", "shifted"):
            self.logs[key][0, 1, 1, 0] = -0.48
            self.outputs[key][0, 1, 0] = 1
        audit = self.drift()
        self.assertEqual(audit["changed_replies"], 0)
        self.assertEqual(audit["fixed_stop_tokens"], 16)
        self.assertEqual(audit["off_support_tokens"], 7 * 4)
        self.assertEqual(audit["teacher_max_abs"], 0)
        self.assertEqual(audit["changed_by_cue"], [0] * 4)

    def test_off_support(self):
        for key in ("fusion", "shifted", "p40"):
            for pos in range(3):
                self.logs[key][0, 0, 1, pos] = -0.1
                if pos:
                    with self.subTest(key=key, pos=pos), self.assertRaises(ValueError):
                        self.drift()
                self.logs[key][0, 0, 1, pos] = 0

    def test_positions_and_reference(self):
        self.outputs["p40"][0, 2, :] = [6, 4, 8]
        self.prior[1]["context"][0, 1, 2, 0] = -0.375
        audit = self.drift()
        self.assertEqual(audit["changed_replies"], 1)
        self.assertEqual(audit["changed_by_cue"], [0, 0, 1, 0])
        self.assertEqual(audit["teacher_max_abs"], 0.375)
        self.prior[0][0, 2, 0] = 7
        with self.assertRaises(ValueError):
            self.drift()

    def test_reject_stop_overlap(self):
        self.support[0] = 8
        with self.assertRaises(ValueError):
            self.drift()
