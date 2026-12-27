from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import decode_ct2_guard as guard
import decode_ct2_report as report
import decode_ct2_study as study


def matrix_trace(us=110000, flags=2):
    total = 140000000
    return study.account(
        [
            (study.STAGES.index("Ruy"), us * 1000, us * 1000, 1500, 512, 2048, flags),
            (study.STAGES.index("Gemm"), 130000000, 130000000 - us * 1000, 0, 0, 0, 0),
            (0, total, total - 130000000, 0, 0, 0, 0),
        ]
    )


def trace(case, profile, warmup):
    return {
        "meeting": case["meeting"],
        "tick": case["tick"],
        "recognition_sha256": case.get("recognition_sha256", warmup),
        "tensors": ["a" * 64],
        "word_count": 8,
        "passes": 1,
        "encoder_us": 141000,
        "cpu_us": 510000,
        "wall_us": 380000,
        "search_us": 165000,
        "alignment_us": 30000,
        "lateness_us": [90] * 11,
        "profile": matrix_trace() if profile else None,
    }


def packets(spec):
    output = []
    for index in range(8):
        arm, repeat, cases = study.layout(index)
        warmup, *rows = [trace(case, arm == "profile", spec["warmup_sha256"]) for case in cases]
        output.append(
            {
                "index": index,
                "arm": arm,
                "repeat": repeat,
                "protocol_sha256": "registered",
                "compute_type": "int8_float32",
                "warmup": warmup,
                "rows": rows,
                "binary_sha256": "f" * 64
                if arm == "profile"
                else spec["build"]["binaries"][study.build.LIBRARY],
                "attempts": [
                    {
                        "tag": f"profile-{index}",
                        "stop": None,
                        "status": 0,
                        "elapsed_s": 12.0,
                        "swapouts": 0,
                        "swap_growth_mib": 0,
                        "initial_gib": 9.0,
                        "min_available_gib": 8.5,
                        "min_free_swap_mib": 1220,
                        "peak_pressure": 1,
                        "cap_mib": 755,
                        "peak_mib": 518,
                    }
                ],
            }
        )
    return output


class GuardTest(unittest.TestCase):
    def test_compiler_descendants_are_counted_without_group_membership(self):
        listing = """345 234 429056 100 /usr/bin/clang++
123 1 20480 0 /opt/homebrew/bin/ninja
234 123 512 0 /bin/sh
789 1 151552 12 /venv/bin/python"""
        self.assertEqual(guard.process_tree(123, listing), ({123, 234, 345}, 419, 789))

    def test_child_worker_does_not_count_as_competing_inference(self):
        self.assertEqual(guard.process_tree(11, "11 5 497664 250 Python"), ({11}, 486, None))

    def test_no_preflight_outside_clearance(self):
        with (
            patch.dict(
                os.environ, DECODE_CT2_FROM="2081-01-01T00:00:00Z", DECODE_CT2_UNTIL="2081-01-01T00:01:00Z"
            ),
            patch.object(guard, "Slot") as slot,
        ):
            with self.assertRaisesRegex(SystemExit, "Outside"):
                guard.supervise(["never"], "unapproved", 40)
            slot.assert_not_called()

    def test_direct_launch_refused(self):
        with patch.dict(os.environ, DECODE_CT2_PARENT="invalid"), self.assertRaisesRegex(SystemExit, "guard"):
            study.worker(0)


class AttributionTest(unittest.TestCase):
    def setUp(self):
        self.spec = study.read(study.DEST)
        self.spec["uncertainty"]["replicates"] = 10

    def test_exact_work_and_flags(self):
        self.assertEqual(report.eligible_ms(matrix_trace(), self.spec), 110)
        for flags in (0, 1, 3, 6, 10, 18, 34, 66):
            self.assertEqual(report.eligible_ms(matrix_trace(flags=flags), self.spec), 0)
        other = matrix_trace()
        other["shapes"][0][2] = 2047
        self.assertEqual(report.eligible_ms(other, self.spec), 0)

    def test_scopes_do_not_double_count_nested_gemms(self):
        data = matrix_trace()
        self.assertEqual(sum(data["exclusive_ns"].values()), 140000000)
        self.assertEqual(data["exclusive_ns"]["Gemm"], 20000000)
        self.assertEqual(data["exclusive_ns"]["WhisperEncoder"], 10000000)
        with self.assertRaisesRegex(ValueError, "overlapping"):
            study.account([(0, 100, 100, 0, 0, 0, 0), (9, 20, 20, 4, 4, 4, 2)])

    def test_invalid_shape_counts_and_root_duration_rejected(self):
        case = study.layout(1)[2][1]
        for field, name, value in (
            ("calls", "Ruy", 2),
            ("inclusive_ns", "WhisperEncoder", 200000000),
            ("exclusive_ns", "Gemm", 10),
        ):
            row = trace(case, True, "")
            row["profile"][field][name] = value
            with self.assertRaises(ValueError):
                study.validate(row, case, True)

    def test_changed_instrumentation_points_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "call site"):
            study.build.instrument('PROFILE("WhisperEncoder"); PROFILE("WhisperEncoder");', 0)
        with self.assertRaisesRegex(ValueError, "call site"):
            study.build.instrument("unknown", study.STAGES.index("Ruy"))

    def test_balanced_repeated_processes_and_reference_controls(self):
        data = packets(self.spec)
        self.assertEqual(
            [p["arm"] for p in data],
            ["wheel", "profile", "profile", "wheel", "profile", "wheel", "wheel", "profile"],
        )
        with patch.object(report, "digest", return_value="registered"):
            results = report.report(self.spec, data)
        self.assertTrue(results["qualified_to_test_kernel"])
        self.assertEqual(results["exact_recognitions"], 128)
        self.assertEqual(results["warmup_exact"], 8)
        self.assertEqual(results["measurements"][0]["timing"]["wheel"]["n"], 30)

    def test_second_pass_must_reproduce_even_with_transcript_parity(self):
        data = packets(self.spec)
        data[2]["rows"][0]["tensors"] = ["b" * 64]
        with patch.object(report, "digest", return_value="registered"):
            self.assertFalse(report.report(self.spec, data)["qualified_to_test_kernel"])

    def test_weak_replicate_or_wrong_timestamp_blocks_qualification(self):
        for field, value in (("recognition_sha256", "e" * 64), ("profile", matrix_trace(99999))):
            data = packets(self.spec)
            for row in data[2]["rows"]:
                row[field] = value
            with patch.object(report, "digest", return_value="registered"):
                self.assertFalse(report.report(self.spec, data)["qualified_to_test_kernel"])

    def test_missing_run_swapout_or_unapproved_repeat_rejected(self):
        data = packets(self.spec)
        with patch.object(report, "digest", return_value="registered"):
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                report.organize(self.spec, data[:-1])
            data[0]["attempts"][0]["swapouts"] = 1
            with self.assertRaisesRegex(ValueError, "Disqualified"):
                report.organize(self.spec, data)
            data[0]["attempts"][0]["swapouts"] = 0
            data[0]["attempts"] *= 2
            with self.assertRaisesRegex(ValueError, "Repeated"):
                report.organize(self.spec, data)


if __name__ == "__main__":
    unittest.main()
