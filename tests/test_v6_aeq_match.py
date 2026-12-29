import hashlib
import io
import json
import struct
import tarfile
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts import v6_aeq_match as audit
from scripts import v6_aeq_pcm as pcm
from scripts import v6_aeq_source as source


def transcripts():
    return "".join(
        f'( arctic_{series}{n:04} "Test {series} {n}." )\n'
        for series, count in (("a", 593), ("b", 539))
        for n in range(1, count + 1)
    ).encode()


def group(n, speakers, text_match=True, full_id=True):
    data = {}
    for role, speaker in zip(pcm.QUARTET, speakers, strict=True):
        if speaker:
            data[role] = pcm.Identity(speaker, (), 1, 16000, 1, 16, 4, role, role, n)
        else:
            data[role] = pcm.Identity(None, ("absent",), 0, 8000, 2, 24, 4, None, None, None)
    key = f"arctic_a{n:04}" if full_id else f"arctic_z{n:04}"
    rows = [{"id": key, "text": "ＴEST, a-1!" if text_match else "Test b 1."}]
    links = {n: {role: f"private_{role}" for role in pcm.QUARTET}}
    indexed = {(n, role): identity for role, identity in data.items()}
    bank = {f"arctic_a{n:04}": "Test a 1.", f"arctic_b{n:04}": "Test b 1."}
    return audit.assemble(rows, links, bank, indexed)[0]


def make_files(root):
    keys = {"Context": "private dialogue"}
    for label in source.CONDITIONS.values():
        keys[label + "_explanation"] = "private reason"
        keys[label + "_response"] = "private " + label
    rows = [{"id": "arctic_b0001", "text": "TEST, b-1!", "contexts": keys}]
    annotations = json.dumps(rows).encode()
    entries, hashes = [], {}
    mirrors = transcripts()
    for key in ("url", "secondary"):
        name = f"cmuarctic.{key}.data"
        (root / name).write_bytes(mirrors)
        hashes[name] = hashlib.sha256(mirrors).hexdigest()
    bundle = root / "synthetic.zip"
    with zipfile.ZipFile(bundle, "w") as z:
        z.writestr(source.JSON, annotations)
        for i, (role, label) in enumerate(source.CONDITIONS.items()):
            wave = struct.pack("<4sI8sIHHIIHH4sIhh", b"RIFF", 40, b"WAVEfmt ", 16, 1, 1,
                               16000, 32000, 2, 16, b"data", 4, i, -2)
            z.writestr(source.AUDIO + role + "_1-3_0001.wav", wave)
            name = f"privatename_{label}.tar.gz"
            path = root / name
            with tarfile.open(path, "w:gz", format=tarfile.USTAR_FORMAT) as tar:
                info = tarfile.TarInfo(f"folder/{label}_1-3_0001.wav")
                info.size = len(wave)
                tar.addfile(info, io.BytesIO(wave))
            hashes[name] = source.digest(path)
            entries.append({"file": name, "bytes": path.stat().st_size})
    with zipfile.ZipFile(bundle) as z:
        counts, links = source.inspect(z, strict=False)
        schema = dict(rows=1, files=4, all_zip_members=5, uncompressed_bytes=sum(i.file_size for i in z.infolist()))
    previous = {
        "source": {"bytes": bundle.stat().st_size, "sha256": source.digest(bundle)},
        "counts": counts, "annotations": hashlib.sha256(annotations).hexdigest(),
        "links": hashlib.sha256(json.dumps(links, sort_keys=True).encode()).hexdigest(),
    }
    provenance = {
        "local": str(root), "transcript": {"bytes": len(mirrors)},
        "official": {"entries": entries, "total_bytes": sum(e["bytes"] for e in entries)},
    }
    plan = {"count": 1, "deliveries": 4, "archives": 4, "hashes": hashes, "roles": source.CONDITIONS}
    return (plan, provenance, previous, {}), schema, bundle


class ArcticJoin(unittest.TestCase):
    def test_registration_and_source_receipt_agree_without_archive_access(self):
        plan, provenance, previous, files = audit._configuration()
        self.assertEqual(plan["archives"], len(provenance["official"]["entries"]))
        self.assertEqual(plan["count"], previous["counts"]["complete"])
        self.assertEqual(plan["deliveries"], plan["count"] * 4)
        self.assertTrue(all(len(digest) == 64 for digest in files.values()))

    def test_exact_bank_and_untrusted_syntax(self):
        raw = transcripts()
        parsed = audit.parse_transcripts(raw)
        self.assertEqual(len(parsed), 1132)
        self.assertEqual(parsed["arctic_b0539"], "Test b 539.")
        for bad in (
            raw + b"\n", raw + b"(run)\n", raw[:-30], raw.replace(b"a0001", b"a0002"),
            raw.replace(b"a0001", b"a0000"), raw.replace(b"b0539", b"b0540"),
            raw.replace(b"Test a 1.", b'x" ) (run) ("'), raw.replace(b"Test a 1.", b"x\\n"),
            raw.replace(b"Test a 1.", b"\xff"), raw.replace(b"Test a 1.", b"\x00"),
        ):
            with self.assertRaises(ValueError):
                audit.parse_transcripts(bad)

    def test_same_digits_and_exact_text_under_another_key_never_substitute(self):
        voices = ["one"] * 4
        self.assertTrue(group(1, voices).joint)
        wrong = group(1, voices, text_match=False)
        self.assertTrue(wrong.full_id)
        self.assertFalse(wrong.text_match)
        self.assertEqual(wrong.transcript, "Test a 1.")
        missing = group(1, voices, full_id=False)
        self.assertFalse(missing.full_id)
        self.assertIsNone(missing.transcript)
        self.assertFalse(missing.joint)

    def test_pairs_include_partial_groups_and_keep_speaker_change_separate(self):
        rows = [
            group(1, ["one"] * 4),
            group(2, ["one", "one", "two", "two"]),
            group(3, ["one", "two", "three", "four"], text_match=False),
            group(4, ["one", None, "two", "two"]),
            group(5, ["one"] * 4, full_id=False),
        ]
        stats = audit.summarize(rows)
        self.assertEqual(stats["groups"]["scripts"], 5)
        self.assertEqual(stats["groups"]["full_id"], 4)
        self.assertEqual(stats["groups"]["text_match"], 3)
        self.assertEqual(stats["groups"]["joint"], 2)
        self.assertEqual(stats["groups"]["joint_single_speaker"], 1)
        self.assertEqual(stats["groups"]["joint_mixed_speaker"], 1)
        self.assertEqual(stats["patterns"]["joint"]["speaker_multiplicities"], {"4": 1, "2+2": 1})
        self.assertEqual(stats["patterns"]["joint"]["roles_with_one_speaker"], 2)
        self.assertEqual(stats["patterns"]["joint"]["role_modal_speaker_matches"], 6)
        self.assertFalse(stats["groups"]["all_aligned_same_speaker"])
        self.assertEqual(stats["roles"][pcm.QUARTET[1]]["issues"]["absent"], 1)
        self.assertEqual(stats["source_audio"]["rates_hz"], {"8000": 1, "16000": 19})
        pairs = stats["pairs"]
        self.assertEqual((pairs["total"], pairs["unresolved"]), (30, 3))
        self.assertEqual((pairs["same"], pairs["different"]), (15, 12))
        self.assertEqual((pairs["joint_same"], pairs["joint_different"]), (9, 6))
        self.assertEqual(pairs["joint_unresolved"], 15)
        self.assertNotIn("three", json.dumps(stats))


class OfflineReplay(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.config, schema, self.bundle = make_files(self.root)
        self.output = self.root / "aggregate.json"
        self.enterContext(patch.object(audit, "_configuration", return_value=self.config))
        self.enterContext(patch.dict(source.SCHEMA, schema))
        self.enterContext(patch.object(source, "ARCHIVE", self.bundle))
        self.enterContext(patch.object(audit, "RESULT", self.output))
        self.console = self.enterContext(redirect_stdout(io.StringIO()))

    def test_cli_replays_exact_aggregate_only(self):
        report, groups = audit.collect()
        self.assertEqual(len(groups), 1)
        self.assertTrue(groups[0].joint)
        self.assertEqual(groups[0].transcript, "Test b 1.")
        self.assertEqual(groups[0].raw["id"], "arctic_b0001")
        self.assertEqual(report["pairs"]["joint_same"], 6)
        audit.main([])
        raw = self.output.read_text()
        self.assertEqual(json.loads(raw), report)
        audit.main(["--verify"])
        for forbidden in ("privatename", "arctic_b0001", "TEST, b", "Test b 1", "private", ".wav", ".tar.gz"):
            self.assertNotIn(forbidden, raw + self.console.getvalue())
        with self.assertRaises(SystemExit):
            audit.main([])
        self.output.write_text(raw + " ")
        with self.assertRaises(SystemExit):
            audit.main(["--verify"])

    def test_reject_bad_inputs_without_disclosing_their_names(self):
        plan, provenance, previous, _ = self.config
        first, second = provenance["official"]["entries"][:2]
        for mapping, key, replacement in (
            (previous, "annotations", "0" * 64), (previous, "links", "1" * 64),
            (first, "file", second["file"]), (first, "file", "../private"),
            (plan["hashes"], "cmuarctic.secondary.data", "9" * 64),
            (plan["hashes"], first["file"], "2" * 64),
            (previous["source"], "bytes", 3),
        ):
            with patch.dict(mapping, {key: replacement}), self.assertRaisesRegex(SystemExit, "^AEQ match rejected$"):
                audit.main([])
            self.assertFalse(self.output.exists())
        mirror = self.root / "cmuarctic.url.data"
        mirror.write_bytes(mirror.read_bytes().replace(b"a0001", b"a0002"))
        with self.assertRaisesRegex(ValueError, "^AEQ match rejected$"):
            audit.collect()
        self.assertFalse(self.output.exists())

    def test_reject_changed_file_even_if_consumed_after_pin_and_tampered_zip(self):
        original = pcm.match

        def change(*args, **kwargs):
            result = original(*args, **kwargs)
            mirror = self.root / "cmuarctic.secondary.data"
            mirror.write_bytes(b"changed")
            return result

        with patch.object(pcm, "match", change), self.assertRaisesRegex(SystemExit, "^AEQ match rejected$"):
            audit.main([])
        self.assertFalse(self.output.exists())
        (self.root / "cmuarctic.secondary.data").write_bytes(transcripts())
        self.bundle.write_bytes(b"!" + self.bundle.read_bytes()[1:])
        with self.assertRaisesRegex(SystemExit, "^AEQ match rejected$"):
            audit.main([])
        self.assertFalse(self.output.exists())
