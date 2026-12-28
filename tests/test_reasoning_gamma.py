import hashlib
import io
import unittest
import zipfile
from collections import Counter
from unittest.mock import patch

from scripts.reasoning_gamma import census, count_session, schema


def columns(*extra):
    names = ("TCU", "Backchannel", "ConversationalRepair", *extra)
    return ["BeginTime", "EndTime", *(f"P{n}{name}" for n in range(1, 5) for name in names)]


def fixture(names, rows, sep=","):
    return (sep.join(names) + "\n" + "".join(
        sep.join([start, end, *(mapping.get(key, "") for key in names[2:])]) + "\n"
        for start, end, mapping in rows
    )).encode()


def archive(blob, change=lambda name: name):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as z:
        for group in ("01", "02", "03"):
            for condition in ("55", "Babble65", "Quiet", "iLombard"):
                name = change(f"Aligned Annotations/Grp{group}_{condition}_aligned.csv")
                if name:
                    z.writestr(name, blob)
        z.writestr("Aligned Annotations/Grp04_55_aligned.csv", b"never read this member")
        z.writestr("__MACOSX/._Grp01_55_aligned.csv", b"not a conversation")
    data = stream.getvalue()
    limits = dict(bytes=len(data), md5=hashlib.md5(data, usedforsecurity=False).hexdigest(),
                  max_bytes=2**20, max_inflated_bytes=32 * 2**20)
    return data, limits


def pair(phrase="ja", attempted="0", end="3.42"):
    return [
        ("0", "9", {"P2TCU": "1"}),
        ("1", "1.41", {"P1TCU": "1", "P1Backchannel": "B", "P1Transcript": "Ja "}),
        ("3", end, {"P1TCU": "0", "P1FTA": attempted, "P1Transcript": phrase}),
    ]


def counts(rows):
    blob = fixture(columns("FTA", "Transcript", "PD"), rows, ";")
    stream = io.BytesIO(blob)
    layout = schema(stream.readline(), {})
    totals = Counter()
    count_session(io.TextIOWrapper(stream), layout, totals)
    return totals


class GammaSupport(unittest.TestCase):
    def test_opens_only_training_and_keeps_failed_attempts(self):
        data, limits = archive(fixture(columns("FTA", "Transcript"), pair()))
        opened = []
        original = zipfile.ZipFile.open

        def track(z, member):
            opened.append(member.filename)
            return original(z, member)

        report = {}
        with patch.object(zipfile.ZipFile, "open", track):
            census(data, limits, report)
        self.assertEqual(len(opened), 12)
        self.assertTrue(all("Grp04" not in name and "__MACOSX" not in name for name in opened))
        self.assertEqual(report["counts"]["fta_0"], 12)
        self.assertEqual(report["counts"]["lexical_pair_ceiling"], 12)
        self.assertEqual(report["counts"]["rows"], 36)

    def test_published_schema_stops_at_header(self):
        raw = fixture(columns(), []) + b"\xff invalid data\n"
        report = {}
        with self.assertRaisesRegex(ValueError, "missing_explicit_fta"):
            census(*archive(raw), report)
        self.assertEqual(report["training_headers"], 1)
        self.assertEqual(report["counts"]["rows"], 0)
        self.assertEqual(report["participant_columns"]["backchannel"], 4)

    def test_unseparated_or_mixed_training_rejected(self):
        for change in (lambda name: "" if "Grp03" in name else name, lambda name: "Grp08/" + name):
            with self.assertRaisesRegex(ValueError, "mixed_group|unseparated_training"):
                census(*archive(b"invalid", change), {})

    def test_prevents_multiple_members_for_one_session(self):
        data, limits = archive(b"invalid", lambda name: name.replace("Quiet", "Babble55"))
        with self.assertRaisesRegex(ValueError, "duplicate_train"):
            census(data, limits, {})

    def test_bound_and_digest_precede_headers(self):
        data, limits = archive(b"invalid")
        for key, value in (("max_bytes", 1), ("md5", "X"), ("max_inflated_bytes", 1)):
            report = {}
            with self.assertRaises(ValueError):
                census(data, {**limits, key: value}, report)
            self.assertFalse(report.get("training_headers"))

    def test_explicit_bid_cannot_be_both_feedback_and_attempt(self):
        rows = pair()
        rows[2][2]["P1Backchannel"] = "B"
        with self.assertRaisesRegex(ValueError, "ambiguous_action"):
            counts(rows)

    def test_no_inference_from_unmarked_complete_or_incomplete_span(self):
        totals = counts(pair(attempted=""))
        self.assertEqual(totals["structural_pair_ceiling"], 0)
        self.assertEqual(totals["fta_0"] + totals["fta_1"], 0)

    def test_different_words_only_count_toward_timing_ceiling(self):
        totals = counts(pair("nej", "1"))
        self.assertEqual(totals["fta_1"], 1)
        self.assertEqual(totals["structural_pair_ceiling"], 1)
        self.assertEqual(totals["lexical_pair_ceiling"], 0)

    def test_exclude_parallel_repair_and_ambiguous_holder(self):
        for key in ("P1ConversationalRepair", "P1PD"):
            rows = pair()
            rows[2][2][key] = "SI" if key.endswith("Repair") else "PD"
            self.assertEqual(counts(rows)["repair_or_parallel"], 1)
        totals = counts(pair() + [("0", "8", {"P3TCU": "1"})])
        self.assertEqual(totals["no_unique_holder"], 2)
        self.assertEqual(totals["structural_pair_ceiling"], 0)

    def test_duration_person_and_holder_must_match(self):
        self.assertEqual(counts(pair(end="3.48"))["structural_pair_ceiling"], 0)
        rows = pair()
        rows[0] = ("0", "2", {"P2TCU": "1"})
        rows.append(("2", "5", {"P3TCU": "1"}))
        self.assertEqual(counts(rows)["structural_pair_ceiling"], 0)
        rows = pair()
        rows[2] = ("3", "3.42", {"P3TCU": "1", "P3FTA": "1"})
        self.assertEqual(counts(rows)["structural_pair_ceiling"], 0)

    def test_no_reuse_of_a_single_backchannel(self):
        totals = counts(pair() + [("4", "4.41", {"P1TCU": "1", "P1FTA": "1", "P1Transcript": "ja"})])
        self.assertEqual(totals["structural_pair_ceiling"], 1)
        self.assertEqual(totals["lexical_pair_ceiling"], 1)
