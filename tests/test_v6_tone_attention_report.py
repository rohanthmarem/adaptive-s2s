import copy
import json
import math
import unittest
from pathlib import Path

from scripts import v6_tone_attention_report as report


class GateTest(unittest.TestCase):
    def setUp(self):
        self.rule = json.loads(
            Path("experiments/encoder_v6/tone_attention_plan.json").read_bytes()
        )["dev"]["gate"]
        self.result = {
            "metrics": {
                "secondary_available": True,
                "window": {
                    "paired": {
                        a: {"both": {"context_only": 35, "control_only": 13, "low": 0.0031}}
                        for a in self.rule["lower_95_positive_vs"]
                    }
                },
            },
            "diagnostics": {
                "paired": {
                    "readout": {
                        "lexical_stop": {"delta": -0.05},
                        "trigram_repetition": {"delta": 0.05},
                    }
                }
            },
        }

    def test_all_required(self):
        self.assertTrue(report.gate(self.result, self.rule, True)["passed"])
        self.assertFalse(report.gate(self.result, self.rule, False)["passed"])
        for a in self.rule["lower_95_positive_vs"]:
            data = copy.deepcopy(self.result)
            data["metrics"]["window"]["paired"][a]["both"]["low"] = 0.0
            with self.subTest(a=a):
                self.assertFalse(report.gate(data, self.rule, True)["passed"])
        self.result["metrics"]["window"]["paired"]["shuffled"]["both"]["context_only"] = 34
        self.assertFalse(report.gate(self.result, self.rule, True)["passed"])

    def test_natural_end_and_loops(self):
        for key, value in [("trigram_repetition", 0.05001), ("lexical_stop", -0.05001)]:
            data = copy.deepcopy(self.result)
            data["diagnostics"]["paired"]["readout"][key]["delta"] = value
            self.assertFalse(report.gate(data, self.rule, True)["passed"])
        self.result["metrics"]["secondary_available"] = False
        self.assertFalse(report.gate(self.result, self.rule, True)["passed"])

    def test_epoch_rollup(self):
        row = {"grad_norm": 1.0, "nll": 3, "stop_nll": 2, "loss": 3.2}
        t = row | {"seconds": 120.0, "epochs": [row, row, row]}
        report.epochs(t)
        for update in [
            {"epochs": [row, row]},
            {"loss": 3.3},
            {"seconds": 0},
            {"seconds": math.nan},
            {"epochs": [row, row, row | {"nll": 2}]},
        ]:
            with self.subTest(update=update), self.assertRaises(ValueError):
                report.epochs(t | update)

    def test_all_outputs_must_match(self):
        path = "b" * 32
        files = {k: "1" * 64 for k in report.ARTIFACTS}
        head = {"hardware": {"device": "T4"}, "design": "locked"}
        data = {
            "job": path,
            "study": "tone_attention",
            "hardware": {"device": "T4"},
            "device": "Tesla T4",
            "source": "signature",
            "plan": "locked",
            "unchanged": True,
            "seconds": 30.0,
            "torch": "a",
            "transformers": "5.27.1",
            "model_sha": "backbone",
            "outputs": files,
            "peak_bytes": 999,
            "validation": {
                "tokens": 998,
                "replay": True,
                "times": {"token_logp": 3, "generated": 8},
            },
            "training": {k: {"seconds": 5} for k in report.job.MODELS},
        }
        report.proof(data, path, head, "signature", "backbone", 998)
        for key, value in [
            ("job", "0" * 32),
            ("source", "changed"),
            ("model_sha", "changed"),
            ("plan", "elsewhere"),
            ("peak_bytes", 0),
            ("seconds", 24),
            ("unchanged", False),
            ("device", "CPU"),
            ("outputs", files | {"notes": "d" * 64}),
            ("training", {}),
            ("transformers", "5.0"),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                report.proof(data | {key: value}, path, head, "signature", "backbone", 998)
        for key, value in [
            ("tokens", 999),
            ("replay", False),
            ("times", {"token_logp": 0, "generated": 8}),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                report.proof(
                    data | {"validation": data["validation"] | {key: value}},
                    path,
                    head,
                    "signature",
                    "backbone",
                    998,
                )
