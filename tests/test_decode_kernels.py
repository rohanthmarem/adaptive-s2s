from __future__ import annotations

import json
import os
import struct
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from decode_kernels import analysis, host, isa
from decode_kernels.__main__ import cli


def spec():
    return json.loads((ROOT / "experiments/decode/kernels/protocol.json").read_bytes())


def transcript(shapes):
    lines = ["cpu 1 1 1", "probe 64 1024", "ort 1.23.2 5000 4012 4010"]
    lines += [f"boundary {i} {j}" for i in range(7) for j in range(10)]
    lines.append("boundaries 140 225480 4013520")
    lines += [f"validate {i}" for i in range(27)] + ["validated 27"]
    for mirror in range(2):
        for i in (range(27) if not mirror else reversed(range(27))):
            s = shapes[i]
            a = (s["k"] + 12) * s["n"]
            b = (4 * s["k"] + 16) * s["n"]
            lines.append(f"start {mirror} {i}")
            lines.append(f"activity {mirror} {i} 3000000 3000001 1 1 {a} {b}")
            for arm, t in (("stock", 1100), ("packed", 1000), ("blas", 550), ("candidate", 490)):
                value = t if s["group"] != "floor" else 20
                lines.append(f"arm {mirror} {i} {arm} 9 9 9 7 7 7" + f" {value} {value} {value}" * 64)
    return "\n".join([*lines, "completed"])


class AnalysisTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = spec()
        cls.shapes = cls.plan["shapes"]
        cls.output = transcript(cls.shapes)
        cls.report = {}
        cls.rows = analysis.parse(cls.output, cls.shapes, cls.report)

    def test_inventory_and_both_directions(self):
        result = analysis.compare(self.shapes, self.rows, self.plan)
        self.assertTrue(result["eligible"])
        self.assertEqual(result["storage"]["u8_bytes"], 229244928)
        self.assertEqual(self.report["timed_samples"], 13824)
        self.assertEqual(self.report["shape_calls"], 12800)
        self.assertEqual(self.report["timed_calls"], 45568)
        costs = result["unweighted_shape_costs"]["stock"]
        self.assertEqual(costs["calls"], 3200)
        self.assertEqual(costs["sessions"], 50)
        self.assertAlmostEqual(costs["warm_cpu_ms"], 3.52)
        self.assertEqual(len(result["tables"]), 4)
        for row in result["tables"]:
            if row["control"] == "packed":
                self.assertAlmostEqual(row["phases"]["cross"]["charged_cpu_ratio"], .51)

    def test_missing_completion_or_dropped_pass_is_not_a_result(self):
        for out in [
            self.output.replace("completed", ""),
            self.output.replace("start 1 26", "start 1 25"),
            self.output.replace("validate 17\n", ""),
            self.output.replace("boundary 1 3\n", ""),
        ]:
            with self.assertRaises(ValueError):
                analysis.parse(out, self.shapes, {})

    def test_thread_activity_fails_closed(self):
        for old, new in [("3000000 3000001", "4000000 3000001"), ("3000001 1 1", "3000001 2 2")]:
            with self.assertRaisesRegex(ValueError, "cpu_budget"):
                analysis.parse(self.output.replace(old, new, 1), self.shapes, {})

    def test_timestamp_order_and_completion(self):
        values = list(range(1, 65))
        s = analysis.summary(values[::-1])
        self.assertEqual((s["p50"], s["p95"], s["max"]), (32.5, 61, 64))
        for bad in (values[:-1], [-2] + values[1:], [0] * 64):
            with self.assertRaises(ValueError):
                analysis.summary(bad)

    def test_charge_can_block_apparent_speedup(self):
        data = deepcopy(self.rows)
        for row in data:
            if self.shapes[row["id"]]["group"] == "floor":
                row["arms"]["packed"]["warm_ns"]["cpu"]["mean"] = 450
        decision = analysis.compare(self.shapes, data, self.plan)
        self.assertFalse(decision["eligible"])
        self.assertEqual(set(decision["failed"]), {"packed_0_cpu", "packed_1_cpu"})

    def test_no_hidden_mirror_tail(self):
        data = deepcopy(self.rows)
        for row in data:
            shape = self.shapes[row["id"]]
            if shape["group"] == "decoder" and shape["m"] == 1 and row["mirror"] == 1:
                row["arms"]["candidate"]["warm_ns"]["wall"]["p95"] = 1001
        decision = analysis.compare(self.shapes, data, self.plan)
        self.assertEqual(decision["failed"], ["packed_1_tail"])

    def test_duplicate_arm_and_incorrect_storage(self):
        with self.assertRaises(ValueError):
            analysis.parse(self.output.replace("arm 0 0 packed ", "arm 0 0 stock "), self.shapes, {})
        with self.assertRaisesRegex(ValueError, "packing_footprint"):
            analysis.parse(self.output.replace("3000001 1 1 ", "3000001 1 1 9", 1), self.shapes, {})

    def test_all_shapes_bounded(self):
        self.assertEqual(len(self.shapes), 27)
        for s in self.shapes:
            m, k, n, dynamic, channels, bias = map(int, cli(s).split())
            self.assertIn(dynamic, (0, 1))
            self.assertTrue(0 < m <= 128 and 0 < k <= 3072 and 0 < n <= 32768)
            self.assertTrue(k % 4 == 0 and n % 64 == 0 and k * n <= 640 * 32768)
            self.assertEqual((channels, bias), (1, 1))


class IsaTest(unittest.TestCase):
    def image(self):
        buffer = bytearray(208)
        struct.pack_into("<6I", buffer, 0, 0xFEEDFACF, isa.ARM64, 0, 2, 1, 152)
        struct.pack_into("<II", buffer, 32, 0x19, 152)
        struct.pack_into("<I", buffer, 96, 1)
        struct.pack_into("<16s16sQQI", buffer, 104, b"__text", b"__TEXT", 0, 20, 184)
        struct.pack_into("<6I", buffer, 184, 0xA1A00000, 0xA1BFFFF3 & ~0x10, 0x6E809400,
                         0xA0800000, 0xD503201F, 0xA1A00000)
        return buffer

    def test_counts_only_executable_section(self):
        image = self.image()
        outer = struct.pack(">7I", 0xCAFEBABE, 1, isa.ARM64, 0, 28, len(image), 2)
        for data in (image, outer + image):
            self.assertEqual(isa.instructions(data, lambda: None),
                             {"text_bytes": 20, "umopa": 2, "other_i8_mopa": 1, "udot": 1})

    def test_reject_unmapped_or_truncated_text(self):
        with self.assertRaisesRegex(ValueError, "text_bounds"):
            isa.text_range(self.image()[:-12])
        with self.assertRaisesRegex(ValueError, "arm64_image"):
            isa.text_range(bytes(512))


class GuardTest(unittest.TestCase):
    def setUp(self):
        self.identities = spec()["controllers"]
        task = self.identities[0]
        self.parent_line = f'{task["parent"]} 2 0.0 {task["command"]}'
        self.child_line = f'{task["child"]} {task["parent"]} 0.0 {task["child_prefix"]} extra'
        self.both = self.parent_line + "\n" + self.child_line

    def test_only_verified_idle_pair_or_absence(self):
        self.assertEqual(host.controllers(self.identities, ""), {})
        self.assertEqual(len(host.controllers(self.identities, self.both)), 2)
        for invalid in [
            self.parent_line, self.child_line, self.both.replace(" 0.0 ", " 0.1 ", 1),
            self.both.replace("--launch", "--unexpected"), self.both.replace("--gpu T4", "--gpu X"),
            self.both.replace("--session ", "--session altered"), self.both + "\n17 2 0.0 other",
        ]:
            with self.assertRaises(SystemExit):
                host.controllers(self.identities, invalid)

    def test_no_unrecognized_local_work(self):
        active = {"pid": 111111111, "command": ".venv/bin/python -m scripts.train", "cpu_pct": 0, "rss_mb": 100}
        self.assertEqual(host.classify([active], {})[0]["category"], "local_workload")
        good = host.controllers(self.identities, self.both)
        child = self.identities[0]["child"]
        item = dict(active, pid=child, command=good[child][:140])
        self.assertEqual(host.classify([item], good)[0]["category"], "remote_controller")
        with self.assertRaises(SystemExit):
            host.classify([dict(item, cpu_pct=0.1)], good)

    def test_thermal_nominal_only(self):
        monitor = object.__new__(host.Watch)
        monitor.record = {}
        with patch.object(host.StatusGuard, "check", return_value=50):
            monitor.thermal = SimpleNamespace(state=lambda: 0)
            self.assertEqual(monitor.check(), 50)
            monitor.thermal = SimpleNamespace(state=lambda: 1)
            with self.assertRaisesRegex(SystemExit, "thermal_state"):
                monitor.check()

    def test_worker_permission_error_cannot_skip_monitor(self):
        monitor = object.__new__(host.Watch)
        monitor.members = lambda pid: [pid]
        with patch.object(host.guard.Guard, "measure_group", side_effect=PermissionError(1, "denied")):
            with self.assertRaises(PermissionError):
                monitor.measure(SimpleNamespace(pid=os.getpid()), "pilot")

    def test_missing_live_group_is_fatal(self):
        monitor = object.__new__(host.Watch)
        monitor.members = lambda pid: []
        with self.assertRaisesRegex(SystemExit, "missing_process_group"):
            monitor.measure(SimpleNamespace(pid=os.getpid(), poll=lambda: None), "compile")


if __name__ == "__main__":
    unittest.main()
