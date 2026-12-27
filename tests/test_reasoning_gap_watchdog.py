import hashlib
import json
import random
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

from reasoning_gap_data import CLOCK
from reasoning_gap_smart_ami_score import Playback, ledger
from reasoning_gap_smart_live import PACKET, SmartDeadline, SmartRule, window
from reasoning_gap_trigger import track
from reasoning_gap_watchdog import (
    METRICS,
    Watch,
    audit,
    compare,
    controller,
    fixed_clock,
    predicted,
    smart_clock,
)
from test_reasoning_gap_smart_ami import annotation

from inkling_duplex.turns import TurnSettings, TurnTaker


def row(stop, wait=31, cost_ms=20):
    return [stop, 0, 0, "", None if wait is None else 0.5, wait, cost_ms * 1_000_000, 0]


def pair(stop, wait):
    return (stop * CLOCK, (stop + wait) * CLOCK)


class WatchdogClocks(unittest.TestCase):
    def test_divergent_realized_clock_needs_bound_baseline(self):
        p = [1] * 6 + [0] * 12 + [1] + [0] * 42
        events, limits, _ = track(p)
        lookup = smart_clock([row(6)])
        with self.assertRaisesRegex(ValueError, "Different gate replay"):
            compare(
                p,
                events,
                limits,
                lookup,
                Watch.SMART,
                annotation(),
                dict.fromkeys(METRICS, 1),
                {},
            )

    def test_report_restores_every_arm_and_numeric_reproducer(self):
        p = [0] * 3 + [1] * 6 + [0] * 7 + [1] + [0] * 100 + [1] * 4 + [0] * 41
        events, limits, _ = track(p)
        lookup = smart_clock([row(9), row(121, 39)])
        captures = {}
        rows = []
        main = {"meetings": [], "lock_sha256": "dummy", "baseline": {}, "estimates": {}}
        holds = annotation()
        gamma = np.full((2, 20), 31)
        gamma[:, 18] = 7
        for i in range(5):
            sample = SimpleNamespace(meeting=f"m{i}", team=f"t{i}", length=6_800_000)
            rows.append((sample, None))
            captures[sample.meeting] = (p, events, limits, lookup)
            record = {"meeting": sample.meeting, "team": sample.team}
            for name, clock in (
                ("fixed_608", fixed_clock(events, [19, 19])),
                ("worker", lookup),
                ("gamma_18", fixed_clock(events, [7, 7])),
                ("gamma_19", fixed_clock(events, [31, 31])),
            ):
                counts = ledger(holds, predicted(clock, events, limits))
                record[name] = {k: counts[k] for k in METRICS}
                main["baseline"][name] = {
                    "macro": [
                        counts["harm"] * 3.6e9 / sample.length,
                        1600 - counts["gain_us"] / 2000,
                    ]
                }
            main["meetings"].append(record)
        mod = "reasoning_gap_watchdog."
        with (
            TemporaryDirectory() as directory,
            patch(mod + "validate", return_value={}),
            patch(mod + "committed", side_effect=[{}, {}, main]),
            patch(mod + "digest", return_value="dummy"),
            patch(mod + "cached", return_value=captures),
            patch(mod + "frozen_rows", return_value=(rows, {})),
            patch(mod + "frozen_output", return_value={"gamma_int8": gamma}),
            patch(mod + "ZipFile"),
            patch(mod + "annotation_archive"),
            patch(mod + "reference", return_value=holds),
            patch(mod + "OUTPUT", Path(directory) / "report.json"),
            patch("builtins.print"),
        ):
            audit()
            report = json.loads((Path(directory) / "report.json").read_bytes())
        smart = report["policies"]["worker"]
        self.assertEqual(smart["changes"]["net_sent"], 5)
        self.assertEqual(smart["changes"]["resumed_short"], 5)
        self.assertEqual(report["policies"]["gamma_18"]["changes"]["added"], 0)
        witness = next(iter(report["examples"]["worker"].values()))
        self.assertEqual(
            witness["local_voiced_runs"], [[1, 6], [0, 7], [1, 1], [0, 39]]
        )
        self.assertEqual(witness["local_stop_to_ready_due"], {"6": [14, 37]})
        self.assertEqual(witness["start"], 3)
        self.assertEqual(witness["release"], 56)
        self.assertEqual(
            witness["release_at_same_voice_offset"],
            {
                "worker": 56,
                "worker_long": 112,
                "fixed_608": 36,
                "gamma_18": None,
                "gamma_19": 112,
            },
        )
        self.assertEqual(witness["change_vs_removing_only_this_endpoint"]["sent"], 1)

    def test_minimum_resumption_can_force_watchdog_after_cancellation(self):
        p = [1] * 6 + [0] * 7 + [1] + [0] * 96
        events, limits, _ = track(p)
        clock = smart_clock([row(6)])
        self.assertEqual(predicted(clock, events, limits), [])
        observed = controller(p, clock, Watch.SMART)
        self.assertEqual(observed.endpoints, [pair(14, 39)])
        self.assertEqual(observed.reasons, {"resumed_short": 1})
        self.assertEqual(controller(p, clock, Watch.LONG).endpoints, [pair(14, 95)])

    def test_accumulated_microbursts_qualify_only_in_controller(self):
        p = [1] * 3 + [0] * 7 + [1] + [0] * 45
        self.assertEqual(track(p)[0], ())
        for name, wait in ((Watch.SMART, 39), (Watch.FIXED, 19)):
            observed = controller(p, {}, name)
            self.assertEqual(observed.endpoints, [pair(11, wait)])
            self.assertEqual(observed.reasons, {"accumulated_short": 1})
        self.assertEqual(controller([1] * 3 + [0] * 100, {}, Watch.SMART).endpoints, [])

    def test_watchdog_distinguishes_abstention_from_scheduled_boundary(self):
        p = [1] * 4 + [0] * 47
        for wait, cause in ((None, "no_audio"), (39, "scheduled")):
            observed = controller(p, smart_clock([row(4, wait)]), Watch.SMART)
            self.assertEqual(observed.endpoints, [pair(4, 39)])
            self.assertEqual(observed.reasons, {cause: 1})

    def test_static_silence_timer_after_short_resumption(self):
        p = [1] * 4 + [0] * 8 + [1] * 2 + [0] * 24
        events, limits, _ = track(p)
        lookup = fixed_clock(events, [19])
        self.assertEqual(predicted(lookup, events, limits), [])
        self.assertEqual(controller(p, lookup, Watch.FIXED).endpoints, [pair(14, 19)])

    def test_packet_quantization_busy_worker_and_timeout(self):
        lookup = smart_clock(
            [
                row(4, 7, 32),
                row(20, 15, 600),
                row(32, 15, 20),
                row(70, 39, 128),
                row(100, None, 0),
            ]
        )
        self.assertEqual(lookup[4], (12, 12))
        self.assertEqual(lookup[20], (31, 39))
        self.assertEqual(lookup[32], (39, 51))
        self.assertEqual(lookup[70], (81, 109))
        self.assertIsNone(lookup[100])

    def test_reconstructed_turns_match_packet_by_packet_adapter(self):
        rng = random.Random(20261227)
        rule = SmartRule.load()
        frame = np.ones(PACKET, np.float32)
        for _ in range(30):
            p = []
            for _ in range(9):
                p += [1] * rng.randint(1, 10) + [0] * rng.randint(1, 46)
            events, limits, _ = track(p)
            rows = []
            for event in events:
                left, right = window(event)
                audio = hashlib.sha256(np.ones(right - left, np.float32)).hexdigest()
                probability = rng.choice((0.0, 0.1, 0.3, 0.7, 0.9, 0.999))
                duration = rng.choice((0, 1, 32, 42, 128, 160, 600)) * 1_000_000
                rows.append(
                    [
                        event.stop,
                        left,
                        right,
                        audio,
                        probability,
                        rule.wait(probability),
                        duration,
                        0,
                    ]
                )
            lookup = smart_clock(rows)
            replay = Playback(np.asarray(p), rows)
            actual = []
            with SmartDeadline(
                replay, None, executor=replay, timer=replay.timer
            ) as gate:
                settings = TurnSettings(end_silence_s=0.224, max_silence_s=1.248)
                taker = TurnTaker(settings, None, None, deadline=gate.deadline)
                for i in range(1, len(p) + 1):
                    for event in taker.step(i * 0.032, gate.feed(frame), 0.032, False):
                        if event.kind == "endpoint":
                            actual.append((round(taker.last_voice * 1e6), i * CLOCK))
                expected = [
                    (q["voice_end_ms"] * 1000, q["release_ms"] * 1000)
                    for q in gate.report()["smart_requests"]
                    if "release_ms" in q
                ]
            self.assertEqual(predicted(lookup, events, limits), expected)
            self.assertEqual(controller(p, lookup, Watch.SMART).endpoints, actual)


if __name__ == "__main__":
    unittest.main()
