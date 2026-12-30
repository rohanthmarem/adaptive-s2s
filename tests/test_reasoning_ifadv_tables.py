import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts import reasoning_ifadv as inventory
from scripts import reasoning_ifadv_tables as audit
from scripts.reasoning_ifadv_support import Recording, Stop, split

HEADER = b"ID\tValue\tstart_ms\tend_ms\tspeaker\tsession\tside\tprivate_other"
SECRET = b"private-\xff-must-stay-opaque"


def key(i):
    return ("F" if i < 24 else "M") + "90" + chr(88 + i // 20) + chr(65 + i % 20)


def pair(i):
    return key(2 * (i % 17)), key(2 * (i % 17) + 1)


def catalog():
    return "".join(
        f"{inventory.BASE}DVA{i + 70}{pair(i)[0][3:]}{inventory.SUFFIX}\n" for i in range(20)
    ).encode("ascii")


def sample_rows():
    result = []
    for i in range(20):
        for j, actor in enumerate(pair(i)):
            side = "AB"[j]
            session = str(70 + i)
            chunk = f"DV{side}{session}{actor}{300 + i}C"
            result.append([
                chunk.encode(), SECRET, str(200 * j).encode(), str(200 * j + 100).encode(),
                actor.encode(), session.encode(), side.encode(), b"private-extra",
            ])
    return result


def table(rows=None, header=HEADER, newline=b"\n"):
    if rows is None:
        rows = sample_rows()
    data = [b"\t".join(row) for row in rows]
    if header is not None:
        data.insert(0, header)
    return newline.join(data) + newline


class TableAuditTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name).resolve()
        self.raw = self.home / "raw"
        self.raw.mkdir()
        self.fct = self.raw / "fct.txt"
        self.ort = self.raw / "ort.txt"
        self.urls = catalog()
        blob = b"blob " + str(len(self.urls)).encode() + b"\0" + self.urls
        pins = patch.multiple(
            inventory, LOCAL=self.home, URL_BYTES=len(self.urls),
            URL_BLOB=hashlib.sha1(blob, usedforsecurity=False).hexdigest(),
        )
        pins.start()
        self.addCleanup(pins.stop)
        self.fct.write_bytes(table())
        self.ort.write_bytes(table(sample_rows()[::-1]).replace(SECRET, b"private-orthography"))

    def hashes(self):
        return {p.stem: [inventory.digest(p.read_bytes())] * 2 for p in (self.fct, self.ort)}

    def seal(self):
        return audit.seal(self.fct, self.ort, self.hashes(), self.urls)

    def report(self):
        locked = self.seal()
        return audit.schema(self.fct, self.ort, locked, self.urls, sha256=inventory.digest(locked))

    def test_reordered_rows_join_by_key_and_use_exact_original_split(self):
        report = self.report()
        self.assertEqual(report["status"], "metadata_only")
        self.assertEqual(report["holds"], [])
        self.assertFalse(report["audio_authorized"])
        self.assertFalse(report["outcome_access"])
        self.assertEqual(report["audio_eligible_recordings"], 0)
        self.assertEqual(report["layout"]["ort"]["positions"]["value"], 1)
        self.assertEqual(report["layout"]["ort"]["unknown_columns"], 1)
        self.assertEqual(report["projection"]["fct"]["ordinal_widths"], {"3": 40})
        self.assertEqual(report["join"]["unique_matches"], 40)
        self.assertEqual(report["join"]["exact_times"], 40)
        self.assertEqual(report["graph"]["component_size_histogram"], {"1": 14, "2": 3})
        expected = split([Recording(i + 70, pair(i), ()) for i in range(20)])[1]
        for name, value in expected.items():
            self.assertEqual(report["graph"][name], value)
        self.assertEqual(report["graph"]["speaker_overlap_across_folds"], 0)

    def test_no_content_projection_or_output(self):
        baseline = self.report()
        projected = []
        original = audit.projected_cells

        def observe(*args, **kwargs):
            cells = original(*args, **kwargs)
            projected.append(set(cells))
            return cells

        with patch.object(audit, "projected_cells", observe):
            self.fct.write_bytes(table().replace(SECRET, b"ID").replace(b"private-extra", b"r"))
            self.ort.write_bytes(table().replace(SECRET, b"not a transcript").replace(b"private-extra", b"ja"))
            changed = self.report()
        self.assertTrue(projected)
        for keys in projected:
            self.assertLessEqual(keys, {"id", "start", "end", "speaker", "channel", "session"})
        self.assertNotEqual(baseline.pop("receipt_sha256"), changed.pop("receipt_sha256"))
        self.assertEqual(baseline, changed)
        for forbidden in ("private", "DVA70", "F90XA", "other", str(self.home)):
            self.assertNotIn(forbidden, json.dumps(baseline) + self.seal().decode())

    def test_no_projection_after_structural_failures(self):
        for data, reason in (
            (table(header=None), "header_missing"),
            (table(header=HEADER.replace(b"Value", b"unknown")), "header_missing"),
            (table(header=HEADER.replace(b"private_other", b"subject")), "ambiguous_role"),
            (table(header=HEADER.replace(b"private_other", b"ID")), "ambiguous_role"),
            (table() + b"bad\trow\n", "ragged_rows"),
            (table() + b"\n", "blank_rows"),
            (table([]), "no_rows"),
            (b"\xff\xfe" + table(), "unsupported_encoding"),
            (table().replace(SECRET, b"\x00", 1), "unsupported_encoding"),
        ):
            with self.subTest(reason=reason), patch.object(audit, "projected_cells", side_effect=AssertionError):
                self.fct.write_bytes(data)
                report = self.report()
                self.assertEqual(report["status"], "schema_hold")
                self.assertIn("fct." + reason, report["holds"])
                self.assertNotIn("projection", report)
                self.assertNotIn("join", report)

    def test_unknown_units_allow_only_independent_identity_audit(self):
        self.fct.write_bytes(table(header=HEADER.replace(b"_ms", b"")))
        report = self.report()
        self.assertIn("fct.time_unit_missing", report["holds"])
        self.assertEqual(report["graph"]["speakers"], 34)
        self.assertEqual(report["join"]["unique_matches"], 40)
        self.assertEqual(report["join"]["checked_times"], 0)
        self.assertEqual(report["join"]["exact_times"], 0)

    def test_qualification_does_not_require_optional_code_columns(self):
        rows = [r[:4] for r in sample_rows()]
        header = b"ID\tvalue\tstart_ms\tend_ms"
        self.fct.write_bytes(table(rows, header))
        report = self.report()
        self.assertEqual(report["status"], "metadata_only")
        self.assertEqual(report["join"]["shared_ids"], 40)
        self.assertEqual(report["graph"]["components"], 17)

    def test_graph_rejects_key_with_second_identity_on_one_side(self):
        rows = sample_rows()
        other = rows[1].copy()
        other[0] = other[0].replace(b"F90XB", b"F90XC")
        other[4] = b"F90XC"
        rows.append(other)
        self.fct.write_bytes(table(rows))
        self.ort.write_bytes(table(rows, newline=b"\r\n"))
        report = self.report()
        self.assertIn("graph.side_cardinality", report["holds"])
        self.assertNotIn("graph", report)

    def test_explicit_header_or_column_units_only(self):
        rows = sample_rows()
        for row in rows:
            row[2] += b"e-3"
            row[3] += b"e-3"
        header = HEADER.replace(b"start_ms", b"XMIN (s)").replace(b"end_ms", b"xmax [seconds]")
        self.fct.write_bytes(b"\xef\xbb\xbf" + table(rows, header, b"\r\n"))
        report = self.report()
        self.assertEqual(report["status"], "metadata_only")
        self.assertTrue(report["layout"]["fct"]["utf8_bom"])
        self.assertEqual(report["layout"]["fct"]["widths"], {"8": 41})
        for row in rows:
            row.append(b"s")
        self.fct.write_bytes(table(rows, HEADER.replace(b"_ms", b"") + b"\ttime_unit"))
        self.assertEqual(self.report()["join"]["exact_times"], 40)
        rows[-1][-1] = b"ms"
        self.fct.write_bytes(table(rows, header + b"\ttime_unit"))
        self.assertIn("fct.time_unit_conflict", self.report()["holds"])

    def test_missing_clock_and_no_timestamp_reconstruction(self):
        self.fct.write_bytes(table(header=HEADER.replace(b"end_ms", b"opaque")))
        report = self.report()
        self.assertIn("fct.clock_columns_missing", report["holds"])
        self.assertEqual(report["join"]["checked_times"], 0)
        rows = sample_rows()
        for row in rows:
            row.append(b"100")
        header = HEADER + b"\tduration_ms"
        self.fct.write_bytes(table(rows, header))
        self.assertEqual(self.report()["status"], "metadata_only")
        rows[0][-1] = b"99"
        self.fct.write_bytes(table(rows, header))
        self.assertIn("fct.duration_mismatch", self.report()["holds"])

    def test_no_rounding_or_clamping_boundaries(self):
        for end, reason in (
            (b"99.999999", "cross.boundary_disagreement"),
            (b"100.0000001", "fct.subnanosecond"),
            (b"0", "fct.nonpositive_interval"),
            (b"900001", "fct.out_of_range"),
            (b"NaN", "fct.invalid_number"),
            (b"1e999", "fct.invalid_number"),
        ):
            rows = sample_rows()
            rows[0][3] = end
            self.fct.write_bytes(table(rows))
            with self.subTest(reason=reason):
                report = self.report()
                self.assertIn(reason, report["holds"])
                self.assertEqual(report["join"]["exact_times"], 39)

    def test_duplicate_and_unmatched_keys_are_never_resolved_by_time(self):
        rows = sample_rows()
        rows[-1] = rows[0]
        self.fct.write_bytes(table(rows))
        report = self.report()
        self.assertIn("fct.duplicate_id", report["holds"])
        self.assertIn("cross.unmatched_ids", report["holds"])
        self.assertEqual(report["projection"]["fct"]["duplicate_rows"], 1)
        self.assertEqual(report["join"]["multiply_joined_ids"], 1)
        self.assertEqual(report["join"]["ort_only"], 1)
        self.assertEqual(report["join"]["unique_matches"], 38)
        self.assertEqual(report["join"]["exact_times"], 38)

    def test_noncanonical_or_wrong_level_keys(self):
        for change, reason in (
            (lambda _: b"", "missing_id"),
            (lambda raw: raw + b"1", "malformed_id"),
            (lambda raw: raw.replace(b"300C", b"0300C"), "ordinal_alias"),
            (lambda raw: raw + b" ", "malformed_id"),
            (lambda raw: raw * 16, "metadata_oversize"),
        ):
            rows = sample_rows()
            rows[0][0] = change(rows[0][0])
            self.fct.write_bytes(table(rows))
            with self.subTest(reason=reason):
                report = self.report()
                self.assertIn("fct." + reason, report["holds"])
                self.assertNotIn("graph", report)

    def test_metadata_must_agree_with_chunk_identity(self):
        for column, reason in ((4, "speaker_conflict"), (5, "session_conflict"), (6, "channel_conflict")):
            rows = sample_rows()
            rows[0][column] = b"opaque-inconsistent"
            self.fct.write_bytes(table(rows))
            report = self.report()
            self.assertIn("fct." + reason, report["holds"])
            self.assertNotIn("graph", report)
            self.assertNotIn("opaque-inconsistent", json.dumps(report))

    def test_unverified_alias_or_roster_blocks_split(self):
        rows = sample_rows()
        rows[1][0] = rows[1][0].replace(b"F90XB", b"F91XB")
        rows[1][4] = b"F91XB"
        for path in (self.fct, self.ort):
            path.write_bytes(table(rows, newline=b"\n" if path == self.fct else b"\r\n"))
        report = self.report()
        self.assertIn("graph.letter_alias", report["holds"])
        self.assertEqual(report["identity"]["letter_aliases"], 1)
        self.assertNotIn("graph", report)

    def test_missing_session_extra_session_and_camera_swap(self):
        for old, new, reason in (
            (b"70", b"69", "fct.session_set"),
            (b"90XA", b"90ZZ", "graph.left_suffix"),
        ):
            rows = sample_rows()
            for row in rows[:2]:
                for i in (0, 4, 5):
                    row[i] = row[i].replace(old, new)
            self.fct.write_bytes(table(rows))
            self.ort.write_bytes(table(rows, newline=b"\r\n"))
            report = self.report()
            self.assertIn(reason, report["holds"])
            self.assertNotIn("graph", report)

    def test_digest_and_catalog_checks_precede_tables(self):
        receipt = self.seal()
        expected = inventory.digest(receipt)
        hashes = self.hashes()
        hashes["fct"][1] = "0" * 64
        with self.assertRaises(Stop):
            audit.seal(self.fct, self.ort, hashes, self.urls)
        hashes["fct"][0] = "0" * 64
        with self.assertRaises(Stop):
            audit.seal(self.fct, self.ort, hashes, self.urls)
        with patch.object(audit, "layout", side_effect=AssertionError):
            with self.assertRaises(Stop):
                audit.schema(self.fct, self.ort, receipt, self.urls, sha256="0" * 64)
            with self.assertRaises(Stop):
                audit.schema(self.fct, self.ort, receipt, self.urls[:-1], sha256=expected)
            self.ort.write_bytes(self.ort.read_bytes() + b"\n")
            with self.assertRaises(Stop):
                audit.schema(self.fct, self.ort, receipt, self.urls, sha256=expected)

    def test_file_and_source_bounds(self):
        with patch.object(audit, "LIMIT", 30), self.assertRaises(Stop):
            self.seal()
        with self.assertRaises(Stop):
            audit.seal(self.ort, self.fct, self.hashes(), self.urls)
        extra = self.raw / "extra"
        extra.write_bytes(b"unrelated")
        with self.assertRaises(Stop):
            self.seal()
        extra.unlink()
        self.ort.unlink()
        self.ort.symlink_to(self.fct)
        with self.assertRaises(Stop):
            self.seal()

    def test_private_cli_and_refusal_preservation(self):
        self.ort.write_bytes(table(header=None))
        urls = self.home / "urls"
        urls.write_bytes(self.urls)
        receipt = self.home / "receipt"
        report = self.home / "report"
        common = ["--root", str(self.raw), "--urls", str(urls)]
        hashes = self.hashes()
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            self.assertEqual(audit.main([
                "seal", *common, "--fct-sha256", *hashes["fct"],
                "--ort-sha256", *hashes["ort"], "--out", str(receipt),
            ]), 0)
            args = [
                "schema", *common, "--receipt", str(receipt),
                "--sha256", inventory.digest(receipt.read_bytes()), "--out", str(report),
            ]
            self.assertEqual(audit.main(args), 3)
            before = report.read_bytes()
            self.assertEqual(audit.main(args), 2)
        self.assertEqual(before, report.read_bytes())
        self.assertEqual(report.stat().st_mode & 0o777, 0o600)
        self.assertIn("ort.header_missing", json.loads(before)["holds"])
        for forbidden in ("private", "DVA70", "F90XA", str(self.home)):
            self.assertNotIn(forbidden, out.getvalue() + before.decode())
