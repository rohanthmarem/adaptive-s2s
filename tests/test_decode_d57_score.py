from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from scripts.decode_d55 import PERIOD, TICK, pin
from scripts.decode_d55.receipts import Journal, recover
from scripts.decode_d57 import ORDER, cohort, protocol
from scripts.decode_d57.guard import admitted, validate
from scripts.decode_d57.score import decision, endpoints, parity, timing


class TrialTests(TestCase):
    def test_exact_source_and_schedule(self):
        clips = cohort()
        self.assertEqual([r["stop"] - r["start"] for r in clips], [126560, 110560, 139200, 128480])
        self.assertEqual([(i, arm) for i, arm in ORDER],
                         [(i, arm) for i in range(4) for arm in (("listen", "wait") if i in (1, 2)
                                                                  else ("wait", "listen"))])
        self.assertEqual(len({r["meeting"] for r in clips}), 4)
        self.assertEqual(len({r["team"] for r in clips}), 4)
        self.assertEqual(sum(r["stop"] - r["start"] for r in clips), 504800)

    def test_scheduled_tail_denominator(self):
        self.assertEqual(endpoints(2 * TICK + 480, 10), [10 + PERIOD, 10 + 2 * PERIOD, 10 + 190000000])
        self.assertEqual(endpoints(2 * TICK, 10), [10 + PERIOD, 10 + 2 * PERIOD])
        self.assertEqual(sum(len(endpoints(n, 0)) - 1 for n in protocol()["input"]["samples"]), 392)

    def test_boundary_strictly_after_and_last_not_scored(self):
        due = [80, 160, 190]
        t = timing(due, [160, 191, 990])
        self.assertEqual((t["misses"], t["excess_ns"], t["max_excess_ns"]), (1, 1, 1))
        self.assertEqual((t["deadlines"], t["unfinished"], t["passes"]), (2, 0, 1))
        self.assertEqual(t["latency_ns"]["max"], 800)

    def test_no_unfinished_or_never_arrived_pass_credit(self):
        t = timing([80, 160, 240, 300], [170, None, None, None])
        self.assertEqual((t["misses"], t["passes"], t["unfinished"], t["deadlines"]), (1, 0, 2, 3))
        self.assertEqual(t["latency_ns"]["n"], 1)
        self.assertEqual(t["excess_ns"], 10)

    def test_no_early_or_truncated_clocks(self):
        for value in ([79, 162], [160], [160, False], [160, 165, 181]):
            with self.assertRaises(ValueError):
                timing([80, 160], value)

    def test_only_frozen_exposed_subset(self):
        spec = protocol()
        self.assertEqual(spec["permits"], {"primary": 4, "stress": 1})
        self.assertFalse(spec["live"] or spec["production_edit"] or spec["shadow"])
        self.assertEqual(spec["input"]["per_arm"]["refreshes"], 28)
        self.assertEqual(spec["input"]["per_arm"]["stops"], 4)


def accepted():
    return dict(slot=0, arm="wait", samples=17600, alignment="ok", word_count=1, outcome="complete",
                identity={k: "a" * 64 for k in protocol()["parity"]["identity"]}
                | dict(hard_code=0, status="accepted", terminal="stop"),
                packets=[dict(pcm="b" * 64, score="d" * 64)],
                updates=[dict(samples=16640, stop=False, lines=[["e" * 64, False]], published=20)],
                reply=dict(frames=[420], stall=4))


class ParityTests(TestCase):
    def setUp(self):
        self.a = accepted()
        self.b = deepcopy(self.a)
        self.b.update(arm="listen")

    def test_output_and_clocks_are_separate(self):
        self.b["updates"][0]["published"] += 1
        self.assertTrue(parity(self.a, self.b)["exact"])

    def test_any_final_mismatch_stays_negative(self):
        for key in protocol()["parity"]["identity"]:
            other = deepcopy(self.b)
            other["identity"][key] = "0" * 64
            self.assertFalse(parity(self.a, other)["exact"], key)

    def test_scores_and_chunks_before_endpoint_matter(self):
        for group, key, replacement in (("packets", "score", "c" * 64), ("packets", "pcm", "c" * 64),
                                        ("updates", "samples", TICK), ("updates", "stop", True),
                                        ("updates", "lines", [["a" * 64, False]])):
            other = deepcopy(self.b)
            other[group][0][key] = replacement
            self.assertFalse(parity(self.a, other)["exact"])

    def test_match_requires_frame_coverage(self):
        self.b["reply"]["frames"] = [419, 1]
        self.assertFalse(parity(self.a, self.b)["exact"])

    def test_matches_declines_without_audio_credit(self):
        for row in (self.a, self.b):
            row["identity"]["status"] = "blocked"
            row["reply"] = dict(frames=[])
        verdict = parity(self.a, self.b)
        self.assertTrue(verdict["exact"])
        self.assertFalse(verdict["accepted"])

    def test_matching_refusals_never_pass(self):
        for row in (self.a, self.b):
            row["outcome"] = "refused"
        self.assertFalse(parity(self.a, self.b)["exact"])

    def test_no_hidden_new_stall(self):
        self.b["reply"]["stall"] = 5
        self.assertTrue(parity(self.a, self.b)["stall_increase"])

    def test_pair_order(self):
        self.b["slot"] = 1
        with self.assertRaises(ValueError):
            parity(self.a, self.b)


def model():
    base = dict(real_pressure=1, refusals=0, capture_cpu_ns=100, turn_cpu_ns=200,
                lanes={k: dict(misses=0, excess_ns=0, max_excess_ns=0, unfinished=0, deadlines=392)
                       for k in ("listener", "foreground", "asr", "joint")},
                tail_ns={k: dict(n=4, sum=40, max=11) for k in ("drained", "closed", "first", "last", "stall")})
    control = deepcopy(base)
    control["lanes"]["listener"].update(misses=1, excess_ns=8000000, max_excess_ns=8000000)
    return dict(wait=control, listen=base), [dict(slot=i, exact=True, accepted=True, stall_increase=False)
                                           for i in range(4)]


class GateTests(TestCase):
    def setUp(self):
        self.arms, self.pairs = model()
        self.b = self.arms["listen"]

    def passes(self):
        return decision("primary", self.arms, self.pairs)["qualified"]

    def test_separate_one_permit_stress_never_qualifies(self):
        self.assertTrue(self.passes())
        self.assertFalse(decision("stress", self.arms, self.pairs)["qualified"])

    def test_no_pressure_inconclusive(self):
        for side in ("wait", "listen"):
            self.arms[side]["real_pressure"] = 0
            self.assertEqual(decision("primary", self.arms, self.pairs)["outcome"], "inconclusive")
            self.arms[side]["real_pressure"] = 1

    def test_better_clock_alone_is_insufficient(self):
        self.arms["wait"]["lanes"]["listener"]["excess_ns"] -= 1
        self.assertFalse(self.passes())

    def test_no_net_listener_miss_saved(self):
        self.arms["wait"]["lanes"]["listener"]["misses"] = 0
        self.assertFalse(self.passes())

    def test_moving_miss_or_positive_excess(self):
        for lane in ("foreground", "asr", "joint"):
            for field in ("misses", "excess_ns", "max_excess_ns"):
                self.b["lanes"][lane][field] = 1
                self.assertFalse(self.passes(), (lane, field))
                self.b["lanes"][lane][field] = 0

    def test_incomplete_or_rejected_remains_negative(self):
        self.pairs[-1]["exact"] = False
        self.assertFalse(self.passes())
        self.pairs[-1]["exact"] = True
        self.b["refusals"] = 1
        self.assertFalse(self.passes())

    def test_no_release_support(self):
        for p in self.pairs:
            p["accepted"] = False
        self.assertFalse(self.passes())

    def test_shifted_lag_and_playout(self):
        for key, value in self.b["tail_ns"].items():
            for metric in ("sum", "max"):
                value[metric] += 1
                self.assertFalse(self.passes(), (key, metric))
                value[metric] -= 1
        self.pairs[0]["stall_increase"] = True
        self.assertFalse(self.passes())

    def test_capture_and_total_cpu_boundaries(self):
        self.b.update(turn_cpu_ns=220, capture_cpu_ns=110)
        self.assertTrue(self.passes())
        for key in ("turn_cpu_ns", "capture_cpu_ns"):
            self.b[key] += 1
            self.assertFalse(self.passes())
            self.b[key] -= 1

    def test_incomplete_deadlines(self):
        self.b["lanes"]["joint"]["unfinished"] = 1
        self.assertFalse(self.passes())


class GuardTests(TestCase):
    def setUp(self):
        self.levels = dict(ram=9394, diskpages=6394, out=900)
        self.swap = [101, 810, 1]
        self.launch = dict(study="D57", mode="primary", pid=42, plan=pin(1), previous=pin(2), grant_ns=30,
                           limit=6144, deadline=246, initial=self.levels, swap_initial=self.swap,
                           after=self.levels, swap_after=self.swap, status="admitted", preflight_ns=3)
        self.proof = self.launch | dict(status="pass", elapsed=100, receipt=pin(3), samples=6, concurrent=1,
                                       rss=10, physical=11, combined=11, empty_group=True, return_code=0)

    def check(self, **extra):
        validate(self.launch, self.proof | extra, "primary", pin(1), pin(2))

    def test_host_floors_and_swap(self):
        self.check()
        for key, value in (("ram", 9393), ("diskpages", 6393), ("out", 901)):
            self.assertFalse(admitted(self.launch, True, 6144, self.levels | {key: value}, self.swap))
        for v in ([101, 809, 1], [102, 810, 1], [101, 810, 2]):
            self.assertFalse(admitted(self.launch, True, 6144, self.levels, v))

    def test_active_floors(self):
        self.check(after=dict(ram=3750, diskpages=2580, out=900))
        with self.assertRaises(ValueError):
            self.check(after=dict(ram=3749, diskpages=2580, out=900))

    def test_rss_physical_peak_and_teardown(self):
        for key, value in (("physical", 12), ("rss", 12), ("combined", (6144 << 20) + 1),
                           ("empty_group", False), ("return_code", 1), ("samples", 0),
                           ("previous", pin(1)), ("elapsed", 247), ("status", "stopped")):
            with self.assertRaises(ValueError):
                self.check(**{key: value})

    def test_interruption_retains_pending_turn(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            journal = Journal(root, "primary", pin(1), pin(2))
            journal.start(*ORDER[0])
            journal.finish(dict(slot=0, arm="wait"))
            journal.start(*ORDER[1])
            trace = recover(root, "primary", pin(1), pin(2), ORDER)
            self.assertEqual((trace["pending"], len(trace["rows"])), (1, 1))
            with self.assertRaises(ValueError):
                recover(root, "stress", pin(1), pin(2), ORDER)
