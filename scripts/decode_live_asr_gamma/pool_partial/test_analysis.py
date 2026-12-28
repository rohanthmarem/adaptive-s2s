from __future__ import annotations

import unittest
from copy import deepcopy

from . import analysis, guard


class Safety(unittest.TestCase):
    def test_held_and_nested_processes(self):
        for event, params in (
            ("subprocess.Popen", ()), ("open", ("Map_Task",)), ("open", ("hcrc",)), ("open", ("a.wav",)),
        ):
            with self.assertRaises(PermissionError):
                guard.reject(event, params)

    def test_quantile(self):
        self.assertEqual(analysis.stats(range(11))["p95"], 9.5)
        self.assertEqual(analysis.stats([-1])["p50"], -1)
        self.assertIsNone(analysis.stats([]))
        with self.assertRaises(ValueError):
            analysis.stats([float("nan")])

    def test_no_imputed_pairs(self):
        wheel = [{"id": i} for i in range(36)]
        arms = {"wheel": wheel, "native": wheel[::2], "shared": deepcopy(wheel)}
        groups = analysis.groups(arms)
        self.assertEqual(groups["shared_A"], wheel[::2])
        self.assertEqual(groups["shared_B"], wheel[1::2])
        self.assertNotIn("native_B", groups)
        arms["native"].pop()
        with self.assertRaises(ValueError):
            analysis.groups(arms)

    def test_stage_denominator(self):
        stages = {
            name: {"calls": 1, "failures": 0, "wall": 4_000_000, "cpu": 10_000_000, "peak_wall": 4_000_000}
            for name in analysis.GRAPHS
        }
        result = analysis.graph_cost([{"events": []}, {"events": [stages]}])
        self.assertEqual(result["updates"], 2)
        self.assertEqual(result["no_graph_work"], 1)
        self.assertEqual(result["wall_ms"]["p50"], 10)
        self.assertEqual(result["cpu_ms"]["sum"], 50)
        turns = [
            {
                "ms": {"endpoint": ep, "queue": 1},
                "trace": {"seconds": {"flush": 0.025, "align": 0.001}},
                "updates": [{"stopping": True, "events": events}],
            }
            for ep, events in ((60, []), (40, [stages]))
        ]
        q = analysis.endpoint_components(turns)["p95"]
        self.assertEqual(q.pop("endpoint"), 59)
        self.assertEqual(q["encoder"], 0.2)
        self.assertAlmostEqual(sum(q.values()), 59)

    def test_mismatches(self):
        turn = {
            "first": 0, "stop": 50, "last_voice": 10, "ms": {"endpoint": 103},
            "trace": {"status": "ok", "received": 50, "consumed": 50, "draining": False},
            "updates": [{"output": "a", "events": [{"encoder": {"calls": 1}}]}],
        }
        row = dict.fromkeys((
            "id", "pcm", "kind", "samples", "text_sha256", "timing_sha256", "silero", "counts", "calls",
            "cache", "unfinished",
        ), 0)
        row.update(endpoints=[turn], abandoned=[], positions={"matched": 7, "both": 3}, cpu=40)
        candidate = deepcopy(row)
        candidate["cpu"] = 20
        candidate["endpoints"][0]["ms"]["endpoint"] = 147
        candidate["endpoints"][0]["updates"][0]["output"] = "b"
        candidate["endpoints"][0]["updates"][0]["events"][0]["encoder"]["calls"] = 2
        candidate["positions"]["matched"] = 6
        result = analysis.compare([row], [candidate], metered=True)
        for field in ("matched_lost", "endpoints", "stage_call_counts"):
            self.assertEqual(result["disagreement"][field], 1)
        self.assertEqual(result["over_32ms_slower"], 1)
        self.assertEqual(result["paired_window_cpu_ms"]["sum"], -20)
        candidate["pcm"] = 1
        with self.assertRaises(ValueError):
            analysis.compare([row], [candidate])
