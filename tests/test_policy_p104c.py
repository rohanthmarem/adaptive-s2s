import importlib.util
import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from scripts import policy_p104c as audit
from scripts.policy_p104 import Fault, archive, digest, encode, panel, persist, run, sha


spec = importlib.util.spec_from_file_location("p104_fixtures", "tests/test_policy_p104.py")
fixtures = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixtures)
FIRST = "answers/phase1-test_emovdb_balanced.json"
SECOND = "answers/phase2-test_emovdb_balanced.json"
SIDECAR = "__MACOSX/answers/._phase2-test_emovdb_balanced.json"
RESOURCE = bytes.fromhex("0005160700020000") + b"\xff" * 211


def bundle(one=b'{"11":"A"}', two=b'{"11":"opt-B"}'):
    return {
        SIDECAR: RESOURCE, SECOND: two.ljust(106427), FIRST: one.ljust(84714),
        "answers/phase1-test_meld_balanced.json": b"\xff",
    }


def read(entries):
    with zipfile.ZipFile(io.BytesIO(fixtures.zipped(entries.items()))) as z:
        return archive.keys(audit.AnswerView(z, fixtures.idle), fixtures.idle)


class AdmissionTests(unittest.TestCase):
    def test_only_authenticated_companion_is_excluded_and_original_order_survives(self):
        data = fixtures.zipped(bundle().items())
        with zipfile.ZipFile(io.BytesIO(data)) as z, self.assertRaises(UnicodeDecodeError):
            archive.keys(z, fixtures.idle)
        with self.assertRaisesRegex(Fault, "fork_identity"):
            read(bundle())
        with patch.dict(audit.ADMISSION["metadata"], sha256=sha(RESOURCE)), zipfile.ZipFile(io.BytesIO(data)) as z:
            view = audit.AnswerView(z, fixtures.idle)
            self.assertEqual([entry.filename for entry in view.infolist()], list(bundle())[1:])
            self.assertEqual(archive.keys(view, fixtures.idle), [(2, digest("11"), "B"), (1, digest("11"), "A")])
            with self.assertRaises(Fault):
                view.open(z.getinfo(SIDECAR))

    def test_missing_wrong_size_alias_or_extra_target_is_terminal(self):
        with patch.dict(audit.ADMISSION["metadata"], target=FIRST), self.assertRaisesRegex(Fault, "fork_target"):
            read(bundle())
        with patch.dict(audit.ADMISSION["metadata"], sha256=sha(RESOURCE)):
            for key in (FIRST, SECOND, SIDECAR):
                rest = bundle()
                raw = rest.pop(key)
                for changed in (rest, rest | {key: raw[:-1]}, rest | {"./" + key: raw}, rest | {key.upper(): raw}):
                    with self.assertRaisesRegex(Fault, "answer_inventory"):
                        read(changed)
            for extra in ("answers/keys.json", "other/" + FIRST, SIDECAR + ".bak", FIRST + "l"):
                with self.assertRaisesRegex(Fault, "answer_inventory"):
                    read(bundle() | {extra: b"{}"})

    def test_full_archive_safety_crc_magic_and_digest_are_independent(self):
        with patch.dict(audit.ADMISSION["metadata"], sha256=sha(RESOURCE)):
            for malformed in ("../other", "unrelated\\name", FIRST.upper()):
                with self.assertRaises(Fault):
                    read(bundle() | {malformed: b"{}"})
            changed = RESOURCE[:-1] + b"X"
            with self.assertRaisesRegex(Fault, "fork_identity"):
                read(bundle() | {SIDECAR: changed})
            data = io.BytesIO()
            with zipfile.ZipFile(data, "w", compression=zipfile.ZIP_STORED) as z:
                for path, raw in bundle().items():
                    z.writestr(path, raw)
            corrupt = data.getvalue().replace(RESOURCE, changed, 1)
            with zipfile.ZipFile(io.BytesIO(corrupt)) as z, self.assertRaises(zipfile.BadZipFile):
                audit.AnswerView(z, fixtures.idle)
        fake = b"X" + RESOURCE[1:]
        with patch.dict(audit.ADMISSION["metadata"], sha256=sha(fake)), self.assertRaisesRegex(Fault, "fork_identity"):
            read(bundle() | {SIDECAR: fake})

    def test_no_decode_or_format_recovery_for_either_document(self):
        with patch.dict(audit.ADMISSION["metadata"], sha256=sha(RESOURCE)):
            for field in ("one", "two"):
                for raw, error in (
                    (b"\xff", UnicodeDecodeError), (b'{"x":"A","x":"B"}', Fault),
                    (b"{broken", ValueError), (b'["not a record"]', Fault),
                ):
                    with self.assertRaises(error):
                        read(bundle(**{field: raw}))


class ReplayTests(unittest.TestCase):
    def test_official_scoring_and_vetoes_survive_reversed_menu_replay(self):
        rows, keys = fixtures.full_fixture()
        documents = {1: {}, 2: {}}
        for i, (phase, _, letter) in enumerate(keys):
            rows[i]["id"] = digest(str(i))
            keys[i] = phase, rows[i]["id"], letter
            documents[phase][str(i)] = letter
        for missing in (False, True):
            if missing:
                del documents[1]["0"]
            raw = fixtures.zipped(bundle(encode(documents[1]), encode(documents[2])).items())
            pinned = fixtures.file_info("synthetic.zip", raw)
            with (
                tempfile.TemporaryDirectory() as tmp,
                patch.object(audit, "FILES", [None, None, pinned]),
                patch.dict(audit.ADMISSION["metadata"], sha256=sha(RESOURCE)),
            ):
                root = Path(tmp).resolve()
                (root / pinned["name"]).write_bytes(raw)
                catalog = {
                    "roster_sha256": persist(root / "roster.json", rows),
                    "population": panel.population(rows), "answers_opened": False,
                }
                expected = fixtures.scored(rows, keys[int(missing):])
                self.assertEqual(audit.evaluate(root, root, catalog, fixtures.idle), expected)
                with patch.object(run, "catalog", return_value=catalog):
                    replay = audit.replay(root, root, {}, catalog, expected, fixtures.idle)
                    self.assertEqual(replay["join_sha256"], expected["join_sha256"])
                    self.assertEqual(replay["support"]["veto"], missing)
                    self.assertFalse(replay["support"]["training_allowed"] or replay["support"]["model_authorized"])
                (root / pinned["name"]).write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
                with self.assertRaisesRegex(Fault, "source_digest"):
                    audit.evaluate(root, root, catalog, fixtures.idle)

    def test_mismatched_roster_or_population_stops_before_key_access(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(run, "source_zip") as opened:
            root = Path(tmp).resolve()
            rows, _ = fixtures.full_fixture()
            seal = persist(root / "roster.json", rows)
            catalog = {"roster_sha256": seal, "population": panel.population(rows), "answers_opened": False}
            for change in ({"roster_sha256": digest([])}, {"population": {}}, {"answers_opened": True}):
                with self.assertRaises(ValueError):
                    audit.evaluate(root, root, catalog | change, fixtures.idle)
            opened.assert_not_called()

    def test_verification_compares_full_catalog_and_census_not_only_join(self):
        catalog = {"roster_sha256": "same", "population": {"rows": 2}}
        census = {"join_sha256": "same", "keys": {"records": 2}}
        with (
            patch.object(run, "catalog", return_value=catalog | {"population": {}}),
            patch.object(audit, "evaluate") as evaluated,
            self.assertRaisesRegex(Fault, "catalog_replay"),
        ):
            audit.replay(None, None, {}, catalog, census, fixtures.idle)
        evaluated.assert_not_called()
        with (
            patch.object(run, "catalog", return_value=catalog),
            patch.object(audit, "evaluate", return_value=census | {"keys": {}}),
            self.assertRaisesRegex(Fault, "census_replay"),
        ):
            audit.replay(None, None, {}, catalog, census, fixtures.idle)

    def test_full_failed_reservation_must_be_bound_to_both_raw_event_files(self):
        for status, seconds in (("partial", 10), ("failed", 7), ("failed", 10)):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                header = {"stage": "census"}
                journal = run.run_journal(root, header)
                journal.begin(10)
                journal.close(status, seconds, 100)
                reopened = run.run_journal(root, header)
                pins = [sha((journal.root / f"{i:06}.json").read_bytes()) for i in range(2)]
                if status == "failed" and seconds == 10:
                    self.assertEqual(audit.failed_window(reopened, pins), journal.summary())
                    with self.assertRaises(ValueError):
                        audit.failed_window(reopened, pins[::-1])
                else:
                    with self.assertRaises(Fault):
                        audit.failed_window(reopened, pins)
