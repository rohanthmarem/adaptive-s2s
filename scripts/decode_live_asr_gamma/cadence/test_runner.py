import json
import unittest
from copy import deepcopy

from . import analysis, cohort
from .plan import ORDER
from .schedule import PACKET, RATE


def turn(duration, candidate):
    seconds = dict.fromkeys(("stop", "flush", "align", "slowest_push", "push", "begin"), 0.001)
    start = 0
    trace = {
        "seconds": seconds, "status": "ok", "error": None, "received": duration,
        "consumed": duration, "draining": False, "peak_pending_samples": PACKET,
    }
    clocks = dict.fromkeys(("endpoint", "recognition", "last_voice", "queue", "drain", "last_word"), 75 if candidate else 100)
    return {
        "first": start, "stop": duration, "last_voice": duration - 19 * PACKET,
        "output": None, "lexical": 2, "fallback": 0, "trace": trace, "ms": clocks, "partials": 2,
        "revisions": 0, "resumed_after_update": 0, "pause_updates": int(candidate),
        "pause_resumes": 0, "final_updates": 1, "native_errors": 0, "retired": True, "repeat": 0,
        "partial_digest": "", "schedule_matches": True, "ordered": True,
    }


def panel():
    rows = [
        {"id": str(i), "pcm": str(i), "kind": analysis.KINDS[i % 3], "samples": 64 * PACKET,
         "block": int(i >= 18), "words": ["a", "b"]}
        for i in range(36)
    ]
    batches = []
    for block, arm in ORDER:
        primary = []
        for row in rows:
            if row["block"] != block:
                continue
            primary.append(row | {
                "calls": 0, "cache": 0, "callback": [1.0] * 64, "blocking": [2.0] * 64, "arrival": [0.5] * 64,
                "counts": {"ref": 2, "hyp": 2, "edits": 0, "trailing_missing": 0, "both": 2, "invalid_intervals": 0},
                "positions": {"matched": 3, "short": 1, "fillers": 0, "both": 3},
                "text_sha256": "", "timing_sha256": "", "silero": "", "unfinished": False, "abandoned": [],
                "invalid_words": 0, "cpu": 11, "wall": 2060, "threads": 6,
                "endpoints": [turn(row["samples"], arm == "cadence")],
            })
        batches.append({"block": block, "arm": arm, "primary": primary, "process_cpu_ms": 320, "process_wall_ms": 38000})
    return rows, batches


class SelectionTest(unittest.TestCase):
    def test_no_activity_in_rounded_margins(self):
        sample = (6400, 9600, "a", "yes")
        meeting = {"samples": 4 * RATE, "meeting": "EN"}
        selected, = cohort.candidates([sample], meeting)
        self.assertEqual(selected["start"], 256)
        self.assertEqual(selected["stop"], 256 + 51 * PACKET)
        self.assertEqual(selected["kind"], "brief")
        for other in ((0, 257, "b", ""), (26000, 26512, "c", ""), (7000, 7100, "a", "no")):
            self.assertEqual(list(cohort.candidates(sorted((sample, other)), meeting)), [])

    def test_ineligible_intervals_and_gaps(self):
        meeting = {"samples": 10 * RATE, "meeting": "IN"}
        for other in ("b", "a"):
            events = [(6400, 9600, "a", "no"), (9600 + cohort.GAP, 18000, other, "uh")]
            self.assertEqual(list(cohort.candidates(events, meeting)), [])
        self.assertEqual(cohort.category(4 * RATE, 9), None)
        self.assertEqual(cohort.category(5 * RATE, 7), None)
        self.assertEqual(cohort.category(5 * RATE, 8), "long")

    def test_balance_and_overlap(self):
        pool = [
            {"kind": kind, "meeting": meeting, "speaker": meeting, "id": cohort.key(i, meeting),
             "start": 100 * i, "stop": 100 * i + 75}
            for i, kind in enumerate(analysis.KINDS * 4) for meeting in ("EN1", "EN2")
        ]
        result = cohort.select(pool + pool, 0)
        self.assertEqual(sum(r["meeting"] == "EN1" for r in result), 9)
        self.assertEqual(len({r["id"] for r in result}), 18)
        self.assertEqual(result, cohort.select(list(reversed(pool)), 0))
        with self.assertRaises(ValueError):
            cohort.select(pool[:3], 0)


class AnalysisTest(unittest.TestCase):
    def test_complete_report_and_order(self):
        rows, batches = panel()
        result = analysis.compare(rows, batches)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        self.assertEqual(result["decision"], "advance")
        self.assertFalse(result["promotion"])
        self.assertEqual(result["all"]["paired"]["endpoint_delta_ms"]["p95"], -25)
        for r, b in ((rows[:-1], batches), (rows, batches[::-1])):
            with self.assertRaises(ValueError):
                analysis.compare(r, b)

    def test_new_final_word_loss_does_not_cancel_with_recovery(self):
        rows, batches = panel()
        batches[1]["primary"][1]["positions"]["matched"] = 1
        batches[0]["primary"][2]["positions"]["matched"] = 1
        result = analysis.compare(rows, batches)
        self.assertEqual(result["decision"], "reject")
        counts = result["all"]["paired"]["counts"]
        self.assertEqual(counts["last_lost"], 1)
        self.assertEqual(counts["last_recovered"], 1)
        self.assertFalse(result["checks"]["words"])

    def test_exit_cpu_includes_teardown(self):
        rows, batches = panel()
        logs = [
            {"block": block, "arm": arm, "wall_s": 39, "cpu_s": 0.6 if arm == "cadence" else 0.5}
            for block, arm in ORDER
        ]
        result = analysis.compare(rows, batches, logs)
        self.assertEqual(result["all"]["cadence"]["process_cpu_ms"], 1200)
        self.assertEqual(result["decision"], "reject")
        with self.assertRaises(ValueError):
            analysis.compare(rows, batches, logs[::-1])

    def test_missing_turns_preserved_with_absent_quantiles(self):
        rows, batches = panel()
        for batch in batches:
            for row in batch["primary"]:
                row["endpoints"] = []
                row["counts"].update(edits=2, trailing_missing=2, both=0, hyp=0)
                row["positions"].update(matched=0, both=0)
        result = analysis.compare(rows, batches)
        self.assertEqual(result["decision"], "inconclusive")
        self.assertIsNone(result["all"]["stock"]["ms"]["endpoint"])
        self.assertEqual(result["all"]["stock"]["wer"], 1.0)

    def test_single_failures_override_latency(self):
        rows, original = panel()
        for key in ("partials", "unretired", "corruption", "errors", "empty", "vad", "process_cpu", "work_cpu", "callback"):
            with self.subTest(key=key):
                batches = deepcopy(original)
                r = batches[1]["primary"][0]
                t = r["endpoints"][0]
                if key == "partials":
                    t["partials"] += 1
                elif key == "unretired":
                    t["retired"] = False
                elif key == "corruption":
                    t["ordered"] = False
                elif key == "errors":
                    t["native_errors"] = 1
                elif key == "empty":
                    t["lexical"] = 0
                elif key == "vad":
                    r["silero"] = "changed"
                elif key == "process_cpu":
                    batches[1]["process_cpu_ms"] += 1
                elif key == "work_cpu":
                    r["cpu"] += 1
                else:
                    r["callback"][3] = 32.01
                result = analysis.compare(rows, batches)
                self.assertEqual(result["decision"], "reject")
                self.assertFalse(result["checks"][key])
