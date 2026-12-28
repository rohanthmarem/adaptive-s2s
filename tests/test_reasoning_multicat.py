import hashlib
import io
import itertools
import sqlite3
import stat
import tempfile
import unittest
import zipfile
from contextlib import closing
from pathlib import Path

from scripts import reasoning_multicat as mc
from scripts.reasoning_direct_store import digest, read
from scripts.reasoning_multicat_stage import PROTOCOL, database_bytes, schema_digest

PLAN = read(PROTOCOL)
TRAIN = {"T001": "TM001"}
HORIZON = 1500000


def turn(actor, start, ap, words="okay", length=100):
    return mc.Turn("T001", actor, words, start * 1000, (start + length) * 1000, mc.links(ap))


def track(member, trial="T001", team="TM001", checksum=None):
    return {
        "restricted": False,
        "dataFile": {
            "filename": f"ClientAudio-Part1_Trial-{trial}_Team-{team}_Member-{member}_V1.wav",
            "filesize": 1024,
            "checksum": {"type": "MD5", "value": checksum or member},
        },
    }


def database(raw):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, value in raw:
            archive.writestr(name, value)
    data = stream.getvalue()
    source = PLAN["label_release"] | {"md5": hashlib.md5(data, usedforsecurity=False).hexdigest()}
    return data, source


def optimum(sets):
    if not sets:
        return 0
    first, *rest = sets
    best = optimum(rest)
    for j, other in enumerate(rest):
        if any(left != right for left in first for right in other):
            best = max(best, 1 + optimum(rest[:j] + rest[j + 1:]))
    return best


class Registration(unittest.TestCase):
    def test_paper_training_only(self):
        split = PLAN["split"]
        self.assertEqual(split["authorized_partitions"], ["train"])
        self.assertEqual(len(split["train_trial_team"]), 28)
        self.assertEqual(len(set(split["train_trial_team"].values())), 15)
        self.assertEqual(PLAN["minima"]["train"], [12, 30, 800, 100, 15])
        self.assertEqual(PLAN["outcome"]["horizon_ms"] * 1000, HORIZON)

    def test_safe_payload(self):
        valid = b"SQLite format 3\x00"
        data, source = database([("multicat.db", valid)])
        self.assertEqual(database_bytes(data, source), valid)
        with self.assertRaisesRegex(ValueError, "zip_checksum"):
            database_bytes(data + b"x", source)
        with self.assertRaisesRegex(ValueError, "database_size"):
            database_bytes(data, source | {"db_max_bytes": 8})
        with self.assertRaisesRegex(ValueError, "zip_limit"):
            database_bytes(data, source | {"zip_max_bytes": 8})
        with self.assertRaisesRegex(ValueError, "unsafe_member"):
            database_bytes(*database([("multicat.db", valid), ("../other", b"")]))
        link = zipfile.ZipInfo("multicat.db")
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        with self.assertRaisesRegex(ValueError, "unsafe_type"):
            database_bytes(*database([(link, valid)]))

    def test_immutable_scoped_read(self):
        with tempfile.TemporaryDirectory() as d:
            name = Path(d) / "sample.db"
            with closing(sqlite3.connect(name)) as conn:
                conn.executescript("""
                    CREATE TABLE trial (id TEXT PRIMARY KEY, team TEXT);
                    CREATE TABLE participant (id TEXT PRIMARY KEY, team TEXT);
                    CREATE TABLE utterance (trial, participant, corrected_text, asr_text,
                                            start_timestamp, end_timestamp, adjacency_pairs);
                    INSERT INTO participant VALUES ('a', 'TM001');
                    INSERT INTO trial VALUES ('T001', 'TM001');
                    INSERT INTO utterance VALUES ('T001', 'a', ' Yes! ', 'no', 1700000000, 1700000001, '1a');
                    INSERT INTO utterance VALUES ('T001', 'a', ' ', 'No!', 1700000000, 1700000001, '2a');
                    INSERT INTO utterance VALUES ('other', 'unknown', 44, NULL, NULL, NULL, 'never');
                """)
            before = name.read_bytes()
            fields = ("trial", "participant", "corrected_text", "asr_text",
                      "start_timestamp", "end_timestamp", "adjacency_pairs")
            self.assertEqual(schema_digest(name), digest({
                "trial": [("id", "TEXT", 0, 1), ("team", "TEXT", 0, 0)],
                "participant": [("id", "TEXT", 0, 1), ("team", "TEXT", 0, 0)],
                "utterance": [(field, "", 0, 0) for field in fields],
            }))
            rows, bad, counts = mc.training_turns(name, TRAIN, ".!?")
            self.assertFalse(bad)
            self.assertEqual([row.words for row in rows], ["yes", "no"])
            self.assertEqual(counts["corrected_nonempty"], 1)
            self.assertFalse(counts["explicit_role_column"])
            self.assertEqual(name.read_bytes(), before)
            self.assertEqual(list(Path(d).iterdir()), [name])


class Support(unittest.TestCase):
    def test_normalization(self):
        terminal = PLAN["pairing"]["punctuation"]
        self.assertEqual(mc.phrase(" Hey,   YOU?...  ", terminal), "hey, you")
        self.assertNotEqual(mc.phrase("Okay?", terminal), mc.phrase("Ok.", terminal))
        self.assertNotEqual(mc.phrase("hey you", terminal), mc.phrase("hey, you", terminal))

    def test_timestamp(self):
        self.assertEqual(mc.stamp("2024-01-01T00:00:00.750Z"), mc.stamp(1704067200750))
        self.assertEqual(mc.stamp(1704067200), mc.stamp("2023-12-31T19:00:00-05:00"))
        self.assertIsNone(mc.stamp("12:23"))
        self.assertIsNone(mc.stamp(0))

    def test_ap_notation(self):
        parts = mc.links("1a++.2b-2+ | 23b")
        self.assertEqual(parts.initiates, {1})
        self.assertEqual(parts.responds, {2, 23})
        self.assertTrue(parts.continued and parts.numbered)
        self.assertFalse(parts.unknown)
        self.assertTrue(mc.links("1a.bad").unknown)

    def test_same_actor_and_track_scope(self):
        roster = {"T001": {"a", "b", "c"}}
        base = [track("a"), track("b"), track("c"), track("d", trial="T777")]
        self.assertEqual(mc.channels(base, TRAIN, roster, set())[0], {"T001"})
        for last in [track("b"), track("c", checksum="a"), track("c", team="TM009"), track("d"),
                     track("c") | {"restricted": True}]:
            valid, _ = mc.channels(base[:2] + [last], TRAIN, roster, set())
            self.assertFalse(valid)
        self.assertFalse(mc.channels(base + [track("c")], TRAIN, roster, set())[0])

    def test_horizon_inclusive_at_right(self):
        rows = [turn("a", 0, "1a"), turn("b", 1600, "1b"), turn("a", 2000, "2a"),
                turn("b", 2100, "2b"), turn("a", 4000, "3a"), turn("b", 5601, "3b")]
        stats, valid = mc.outcomes(rows, HORIZON)
        self.assertEqual(stats["timely_edges"], 1)
        self.assertEqual(stats["already_started_edges"], 1)
        self.assertEqual(stats["late_edges"], 1)
        self.assertEqual(valid, [(rows[0], "b")])

    def test_both_roles_and_overlap(self):
        rows = [turn("a", 0, "1a"), turn("b", 200, "1b-1"), turn("c", 210, "1b-2"),
                turn("a", 1000, "2a"), turn("b", 1050, "2b-1"), turn("c", 1200, "2b-2")]
        stats, valid = mc.outcomes(rows, HORIZON)
        self.assertFalse(valid)
        self.assertEqual(stats["both_timely_sources"], 1)
        self.assertEqual(stats["overlap_or_unresolved_sources"], 1)

    def test_continuations_and_multiple_chains(self):
        rows = [turn("a", 0, "2a"), turn("a", 2000, "2a+"), turn("b", 2200, "2b.3a"),
                turn("b", 2400, "2b+"), turn("c", 2600, "3b")]
        stats, valid = mc.outcomes(rows, HORIZON)
        self.assertEqual(stats["timely_edges"], 2)
        self.assertEqual(valid, [(rows[1], "b"), (rows[2], "c")])

    def test_wrong_pair_number_cannot_link(self):
        rows = [turn("a", 0, "1a"), turn("b", 200, "2b")]
        self.assertFalse(mc.outcomes(rows, HORIZON)[1])
        self.assertEqual(list(mc.possible_partners(rows[0], rows, HORIZON)), [])

    def test_unknown_time_relaxes_ceiling_only(self):
        rows = [turn("a", 100, "1a"), turn("b", 250, "1b"), turn("a", 650, "2a"),
                mc.Turn("T001", "c", "test", None, None, mc.links("2b"))]
        self.assertEqual(mc.ceilings({"T001": rows}, HORIZON)["possible_timely_reversals"]["nonreused_pairs"], 1)
        self.assertEqual(len(mc.outcomes(rows, HORIZON)[1]), 1)

    def test_multiple_initiators_censored(self):
        rows = [turn("a", 200, "5a-1"), turn("c", 210, "5a-2"), turn("b", 400, "5b")]
        counts, candidates = mc.outcomes(rows, HORIZON)
        self.assertEqual(counts["ambiguous_or_incomplete_chains"], 1)
        self.assertFalse(candidates)

    def test_unrelated_trial_denied(self):
        with self.assertRaisesRegex(ValueError, "unauthorized_trial"):
            mc.audit([turn("a", 0, "1a")], {"T002": "TM001"}, [], set(), PLAN)

    def test_optimistic_malformed_annotation(self):
        rows = [turn("a", 0, "1a"), turn("b", 200, "1b"), turn("a", 900, "malformed"),
                turn("c", 1200, "2b")]
        bounds = mc.ceilings({"T001": rows}, HORIZON)
        self.assertEqual(bounds["possible_timely_reversals"]["nonreused_pairs"], 1)
        self.assertEqual(mc.nominal_pairs(mc.outcomes(rows, HORIZON)[1])["nonreused_pairs"], 0)

    def test_maximum_matching_oracle(self):
        choices = [{"b"}, {"c"}, {"b", "c"}]
        for size in range(7):
            for sets in itertools.combinations_with_replacement(choices, size):
                self.assertEqual(mc.upper_capacity(sets), optimum(sets))

    def test_no_reuse_no_cross_actor_pairing(self):
        a, b = turn("a", 100, "1a"), turn("b", 100, "2a")
        self.assertEqual(mc.nominal_pairs([(a, "b"), (b, "c")])["nonreused_pairs"], 0)
        count = mc.nominal_pairs([(a, "b"), (a, "b"), (a, "c")])
        self.assertEqual(count["nonreused_pairs"], 1)

    def test_end_to_end_disjoint_ceiling(self):
        rows = [turn("a", 0, "1a"), turn("b", 200, "1b"), turn("a", 500, "2a"),
                turn("c", 820, "2b"), turn("a", 1000, "3a"), turn("c", 1500, "3b")]
        result = mc.audit(rows, TRAIN, [track(c) for c in "abc"], set(), PLAN)
        self.assertEqual(result["optimistic"]["possible_timely_reversals"]["nonreused_pairs"], 1)
        self.assertEqual(result["mapped_unverified"]["nonreused_pairs"], 1)
        self.assertEqual(result["decision"], "stop_training_support")
        self.assertFalse(result["eligible_for_audio"])
