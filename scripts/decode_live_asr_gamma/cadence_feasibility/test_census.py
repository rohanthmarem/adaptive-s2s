from __future__ import annotations

import os
import unittest
from collections import Counter, defaultdict
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from itertools import combinations, product
from random import Random
from types import SimpleNamespace
from unittest.mock import patch
from xml.etree import ElementTree

from . import census, contingency, eligibility as e, guard, inventory


def row(name, start, stop, kind="brief", actor="a", source="file", preceding=10000):
    return {
        "id": name, "start": start, "stop": stop, "kind": kind, "actor": actor, "recording": source,
        "site": "EN", "preceding_gap": preceding, "lexical": name, "speech_span": stop - start,
        "words": 1, "short_words": 0, "fillers": 0, "internal_pauses": 0,
    }


def score(rows, priority):
    counts = Counter(r["kind"] for r in rows)
    return (*[counts[k] for k in priority], len(rows))


def feasible(rows):
    for a, b in combinations(rows, 2):
        if a["recording"] == b["recording"] and min(a["stop"], b["stop"]) > max(a["start"], b["start"]):
            return False
    return True


class Allocation(unittest.TestCase):
    def test_joint_maxima_need_not_sum(self):
        rows = [row("a", 0, 10, "long"), row("b", 0, 4), row("c", 4, 10), row("d", 10, 20, "regular")]
        report, witness = e.capacity(rows, 1)
        self.assertEqual(report["independent_maxima"], {"long": 1, "regular": 1, "brief": 2})
        self.assertEqual(report["maximum_total"], 3)
        self.assertEqual(report["long_first"]["all"]["windows"], 2)
        self.assertEqual(report["raw"]["overlap_pairs"], 2)
        self.assertIsNone(witness)

    def test_intervals_match_brute_force_including_touching_edges(self):
        rng = Random(7059)
        for _ in range(24):
            rows = [
                row(str(i), a, a + rng.randrange(1, 7), rng.choice(e.KINDS), source=rng.choice("AB"))
                for i, a in enumerate(rng.choices(range(16), k=8))
            ]
            subsets = [s for n in range(9) for s in combinations(rows, n) if feasible(s)]
            for priority in (e.KINDS, ()):
                chosen = e.best_intervals(rows, priority)
                self.assertEqual(score(chosen, priority), max(score(s, priority) for s in subsets))
                self.assertEqual(chosen, e.best_intervals(rows[::-1], priority))

    def test_duplicate_source_name_and_conflicting_annotation(self):
        a = row("a", 0, 7)
        b = a | {"id": "b", "site": "IN"}
        self.assertEqual(e.unique([b, a]), [a])
        with self.assertRaises(ValueError):
            e.unique([a, b | {"actor": "other"}])

    def test_matching_can_reassign_and_limits_repeated_speakers(self):
        rng = Random(83044)
        for _ in range(20):
            pools = [
                [row(f"{i}:{j}", i * 10 + j, i * 10 + j + 1, k, rng.choice("abcdef")) for j in range(4)]
                for i, k in enumerate(e.KINDS)
            ]
            chosen = e.cover(sum(pools, []), 2)
            maximum = max(
                len({r["actor"] for group in solution for r in group})
                for solution in product(*(combinations(pool, 2) for pool in pools))
            )
            self.assertEqual(len({r["actor"] for r in chosen}), maximum)
            self.assertEqual(score(chosen, e.KINDS), (2, 2, 2, 6))
            self.assertTrue(feasible(chosen))

    def test_gap_filter_does_not_change_cuts(self):
        rows = [row(str(i), i * 100, i * 100 + 50, k, preceding=f * 512)
                for i, (k, f) in enumerate(zip(e.KINDS, (12, 16, 19), strict=True))]
        report, witnesses = e.census(rows, 1)
        self.assertEqual([report[k]["raw"]["all"]["windows"] for k in ("original", "gap512", "gap608")], [3, 2, 1])
        self.assertEqual(witnesses["original"], rows)
        self.assertIsNone(witnesses["gap512"])
        self.assertTrue(census.independent_needed({"capacity": report}, {}))

    def test_prior_overlap_unions_both_sources(self):
        actor = e.digest(["ami", "A"])
        rows = [row("a", 0, 8000, actor=actor), row("b", 4000, 16000, actor=actor)]
        spans = [("file", 8000, 16000, ["A"]), ("file", 12000, 18000, ["B"]), ("copy", 0, 99999, ["C"])]
        self.assertEqual(inventory.overlap(rows, spans), {
            "shared_speakers": 1, "shared_recordings": 1, "overlapping_windows": 1, "overlapping_s": 0.5,
        })


class Timing(unittest.TestCase):
    def test_prior_source_is_excluded_before_joint_eligibility(self):
        from ..cadence import cohort

        meetings = [
            {"meeting": k, "split": "train", "samples": 260000, "speakers": {"A": k}, "audio_sha256": k}
            for k in ("EN01", "IN01")
        ]
        rows = [(1, 1.4)] + [(a + i / 2, a + (i + 1) / 2) for a, n in ((4, 4), (9, 10)) for i in range(n)]
        xml = "<words>" + "".join(f'<w starttime="{a}" endtime="{b}">ok</w>' for a, b in rows) + "</words>"
        sources = {
            inventory.MANIFEST: meetings,
            inventory.MIXES: {m["meeting"]: m["audio_sha256"] for m in meetings},
            inventory.SECONDARY / "registration.json": {"files": defaultdict(str)},
            inventory.SECONDARY / "prepare.failure.json": {
                "eligible": {site: {k: 1 for k in e.KINDS} for site in ("EN", "IN")}
            },
        }
        spec = {
            "ami": {"annotation_sha256": cohort.MANUAL_SHA}, "registration_sha256": "", "failure_sha256": "",
            "target_per_length": 1,
        }
        inputs = SimpleNamespace(read=lambda path, *_: sources[path], check=lambda *_: None)
        history = set(), {"IN01"}, set(), {"prior_asr": [("IN01", 0, 260000, ["IN01"])]}, {}
        with (
            patch.object(inventory, "ZipFile", return_value=nullcontext(SimpleNamespace(read=lambda _: xml))),
            patch.object(inventory, "history", return_value=history),
        ):
            result, pool, selections, blocked = inventory.ami(inputs, spec, None, lambda: None)
        self.assertEqual(len(pool), 3)
        self.assertEqual({r["site"] for r in selections["gap608"]}, {"EN"})
        self.assertEqual(blocked, {"IN01", "EN01"})
        self.assertEqual(result["excluded"]["meeting_or_file_alias_windows"], 3)
        self.assertFalse(census.independent_needed(result, {"min_actors": 1, "min_long_actors": 1}))
        self.assertTrue(census.independent_needed(result, {"min_actors": 1, "min_long_actors": 2}))

    def test_candidate_retains_full_margins_and_latest_occupancy(self):
        from ..cadence.cohort import candidates

        stream = [(0, 5000, "A", ""), (1000, 3000, "B", "")]
        stream.extend([(14728, 16728, "C", "um"), (20824, 23001, "C", "yes")])
        cuts = list(candidates(stream, {"meeting": "M", "samples": 40000}))
        self.assertEqual(len(cuts), 1)
        item, = e.describe(cuts, stream, "file", "IN", "ami")
        self.assertEqual(item["preceding_gap"], 608 * 16)
        self.assertEqual(item["internal_pauses"], 1)
        self.assertEqual(item["short_words"], 2)
        self.assertEqual(item["fillers"], 1)
        self.assertEqual(item["start"], 14728 - 12 * 512)
        self.assertGreaterEqual(item["stop"], 23001 + 32 * 512)
        self.assertEqual((item["stop"] - item["start"]) % 512, 0)
        with self.assertRaises(ValueError):
            list(e.describe([cuts[0] | {"stop": item["stop"] - 512}], stream, "file", "EN", "ami"))

    def test_absent_or_untimed_icsi_track_is_occupied(self):
        xml = '<segment xmlns:nite="http://nite.sourceforge.net/" starttime="1" endtime="2" participant="A">' \
              '<nite:child href="M.A.words.xml#id(a)..id(b)"/></segment>'
        segment = ElementTree.fromstring(xml)
        words = [ElementTree.fromstring(s) for s in
                 ('<w c="W" starttime="1" endtime="1.2">Fine</w>', '<w c=".">.</w>')]
        pos = {"a": 0, "b": 1}
        self.assertEqual(contingency.region(segment, words, pos, "M.A"), [(16000, 19200, "A", "fine")])
        words[0].attrib.pop("endtime")
        self.assertEqual(contingency.region(segment, words, pos, "M.A"), [(16000, 32000, "A", "")])
        self.assertEqual(contingency.region(segment, words, pos, "M."), [(16000, 32000, "", "")])
        with self.assertRaises(ValueError):
            contingency.region(segment, words, pos, "M.B")

    def test_only_permitted_word_members_can_be_read_once(self):
        fake = SimpleNamespace(read=lambda name: name)
        reader = inventory.ArchivedWords(fake, {"meeting": "M", "speakers": {"A": "person"}})
        reader.read("words/M.A.words.xml")
        for name in ("words/M.A.words.xml", "words/N.A.words.xml", "words/M.B.words.xml"):
            with self.assertRaises(ValueError):
                reader.read(name)


class Limits(unittest.TestCase):
    def test_file_scope_and_process_boundaries(self):
        rules = census.permissions()
        rules("open", (inventory.POLICY, "r", os.O_RDONLY))
        rules("open", (census.CATALOG, "x", os.O_WRONLY | os.O_CREAT | os.O_EXCL))
        for event, args in (
            ("open", ("data/conversation/audio/M.wav", "r", os.O_RDONLY)),
            ("open", (inventory.ICSI, "r", os.O_RDONLY)),
            ("open", (census.RESULT, "w", os.O_WRONLY | os.O_TRUNC)),
            ("open", ("data/conversation/mock.py", "r", os.O_RDONLY)),
            ("os.listdir", ("data/conversation/hcrc",)), ("os.scandir", ("out/x/map_task",)),
            ("import", ("onnxruntime",)), ("ctypes.dlopen", ("libxyz.dylib",)),
            ("subprocess.Popen", ()), ("socket.connect", ()),
        ):
            with self.assertRaises(PermissionError):
                rules(event, args)

    def test_each_guard_trip_and_rolling_swap_floor(self):
        limits = {"period_s": 0.04, "stability_s": 10, "launch_gib": 9, "live_gib": 5.5, "cap_mib": 380, "pressure": 1}
        end = datetime.now(UTC) + timedelta(minutes=2)
        reading = SimpleNamespace(pressure=1, available=9.0, used=700, free=300)
        memory = SimpleNamespace(stats=SimpleNamespace(remaining=[0, 0, 0, 420]))
        slot = SimpleNamespace(memory=memory, sample=lambda: reading)
        fake = SimpleNamespace(resident_bytes=1, peak_physical_bytes=1, physical_bytes=1)
        with (
            patch.object(guard, "Slot", return_value=slot),
            patch.object(guard, "threads", return_value=1) as threads,
            patch.object(guard, "usage", return_value=fake),
            patch.object(guard.resource, "getrusage", return_value=SimpleNamespace(ru_maxrss=1)),
        ):
            trips = ("available_memory", "pressure_or_threads", "swap", "growth", "thread", "memory_cap", "deadline")
            for reason in trips:
                with self.subTest(reason=reason):
                    g = guard.Guard(limits, end)
                    g.sample()
                    g.stable = True
                    reading.available = 5.5
                    reading.used -= 2
                    g.sample()
                    if reason == "available_memory":
                        reading.available = 5.49
                    if reason == "pressure_or_threads":
                        reading.pressure = 2
                    if reason == "swap":
                        memory.stats.remaining[3] += 1
                    if reason == "growth":
                        reading.used += 1
                    if reason == "thread":
                        threads.return_value = 2
                    if reason == "memory_cap":
                        fake.peak_physical_bytes = 380 * 2**20 + 1
                    if reason == "deadline":
                        g.end = datetime.now(UTC)
                    error = {"growth": "swap", "thread": "pressure_or_threads"}.get(reason, reason)
                    with self.assertRaisesRegex(SystemExit, error):
                        g.sample()
                    reading.available, reading.pressure, threads.return_value, fake.peak_physical_bytes = 9, 1, 1, 1


if __name__ == "__main__":
    unittest.main()
