import copy
import unittest
from unittest.mock import patch

import numpy as np

from scripts import v6_rule_transfer_report as report


def raw():
    return {
        key: np.arange(1152 * count, dtype=np.float32).reshape(count, -1) + 1000 * i
        for i, (key, count) in enumerate(report.ARMS.items())
    }


def twins():
    return {
        key: np.tile(v, 384).reshape(-1, 3).astype(np.int64).reshape(-1)
        + np.repeat(np.arange(384) * 3, 3)
        for key, v in {"fallback": [0, 1, 0], "swapped": [1, 0, 0], "no_cue": [0, 0, 0]}.items()
    }


class Report(unittest.TestCase):
    def test_canonical_tag_for_all_decoders_and_unmapped_control(self):
        scores = raw()
        saved = copy.deepcopy(scores)
        with patch("scripts.v6_rule_transfer_data.dev_key", side_effect=AssertionError):
            mapped = report.ingress(scores, twins())
        self.assertEqual(
            set(mapped),
            {
                "attention",
                "learned_absence",
                "mean",
                "shuffled",
                "reader",
                "reader_absence",
                "reader_shuffled",
                "no_cue",
                "no_rule",
                "swapped",
                "base",
                "ce",
                "dpo",
            },
        )
        for k, source in scores.items():
            self.assertTrue(np.array_equal(source, saved[k]))
            target = source if k == "no_rule" else source[:, twins()["fallback"]]
            np.testing.assert_array_equal(mapped[k], target)
        for k, source in {"learned_absence": "attention", "reader_absence": "reader"}.items():
            np.testing.assert_array_equal(mapped[k], scores[source])
        for k in ("no_cue", "swapped"):
            np.testing.assert_array_equal(mapped[k], scores["attention"][:, twins()[k]])
        self.assertEqual(mapped["base"].shape, (1, 1152))
        self.assertEqual(mapped["no_rule"].shape, (3, 1152))

    def test_malformed_original_and_controls_fail_before_assignment(self):
        scores = raw()
        for k in ("dpo", "reader", "shuffled", "mean", "no_rule"):
            with self.assertRaises(ValueError):
                report.ingress(scores | {k: scores[k][..., :-1]}, twins())
            bad = copy.deepcopy(scores)
            bad[k][0, 0] = np.nan
            with self.assertRaises(ValueError):
                report.ingress(bad, twins())
        with self.assertRaises(ValueError):
            report.ingress(scores | {"key": scores["ce"]}, twins())
        for k in twins():
            for v in (-1, 1152):
                bad = twins()
                bad[k][0] = v
                with self.assertRaises(ValueError):
                    report.ingress(scores, bad)
            with self.assertRaises(ValueError):
                report.ingress(scores, twins() | {k: twins()[k].astype(np.float32)})
            bad = twins()
            bad[k][2] = 1
            with self.assertRaises(ValueError):
                report.ingress(scores, bad)

    def test_wrong_label_order_or_epoch_truncation(self):
        epoch = {"mean_loss": 0.8, "max_grad_norm": 4, "steps": 64}
        panel = {
            arm: [
                {
                    "pooling": "reader",
                    "seed": s,
                    "reload_exact": True,
                    "steps": 768,
                    "max_grad_norm": 4,
                    "epochs": [epoch | {"epoch": n} for n in range(1, 13)],
                }
                for s in report.SEEDS
            ]
            for arm in ("reader", "shuffled")
        }
        report.training(panel)
        with self.assertRaises(ValueError):
            report.training(panel | {"shuffled": panel["shuffled"][::-1]})
        panel["reader"][0]["epochs"].pop()
        with self.assertRaises(ValueError):
            report.training(panel)

    def test_replay_every_paired_call_and_clock_before_acceptance(self):
        flags = {"full_tap_exact": True, "metadata_exact": True, "logit_exact": True}
        entry = {
            "order": "AB",
            "full_length": 136,
            "exclusive_end": 130,
            "A_logit": 0.5,
            "B_logit": 0.5,
            "A_ask": True,
            "B_ask": True,
            "A_ns": 2000000,
            "B_ns": 1000000,
            "abs_logit_delta": 0.0,
            "action_match": True,
        }
        rows = [entry | {"index": i, "order": "AB" if i % 2 == 0 else "BA"} for i in range(512)]
        audits = [
            entry | {"index": i, "A_control": flags, "B_control": flags, "oracle_logit": 0.5}
            for i in (0, 1, 127, 128, 255, 256, 510, 511)
        ]
        totals = {
            k + "_ms": {"sum": n * 512, "p50": n, "p95": n, "max": n}
            for k, n in (("A", 2), ("B", 1))
        }
        totals.update(
            paired_ratio_A_over_B_p50=2.0,
            paired_ratio_by_order_p50={"AB": 2.0, "BA": 2.0},
            paired_delta_ms_p50=-1.0,
            paired_delta_ms_p95=-1.0,
            completed_pairs=512,
            timed_calls=1024,
            exact_logits=512,
            max_abs_logit_delta=0.0,
            action_mismatches=0,
            full_tokens_per_arm=512 * 136,
        )
        packet = {
            "study": "D32b",
            "status": "passed",
            "rows": rows,
            "audits": audits,
            "summary": totals,
            "parity_pass": True,
            "speedup": True,
            "identity": {"ok": True},
            "first_failure": None,
            "failures": [],
        }
        self.assertTrue(report.timing(packet)["speedup"])
        for key, value in (
            ("A_ns", 3),
            ("B_logit", 0.501),
            ("A_ask", False),
            ("order", "BA"),
            ("index", 66),
        ):
            bad = copy.deepcopy(packet)
            bad["rows"][64][key] = value
            with self.assertRaises(ValueError):
                report.timing(bad)
        failure = {
            "status": "parity_failed",
            "parity_pass": False,
            "speedup": False,
            "first_failure": {"code": "action_changed"},
        }
        self.assertFalse(report.timing(packet | failure)["speedup"])

    def test_requires_a_pinned_score_packet_before_importing_labels(self):
        with (
            patch.object(report, "committed", return_value={"job": "a" * 32}),
            patch.object(report, "checked", return_value=({}, {})),
            patch("scripts.v6_rule_transfer_data.dev_key") as key,
        ):
            with self.assertRaises(ValueError):
                report.grade()
            key.assert_not_called()

    def test_fabricated_timing_pass_refused(self):
        with self.assertRaises(ValueError):
            report.timing(
                {
                    "study": "D32b",
                    "status": "passed",
                    "rows": [],
                    "audits": [],
                    "summary": {},
                    "parity_pass": True,
                    "speedup": True,
                }
            )
