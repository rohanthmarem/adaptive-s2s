import hashlib
import io
import json
import stat
import tempfile
import unittest
import wave
import zipfile
from pathlib import Path

from scripts import policy_sina_common as common
from scripts import policy_sina_source as source


def wav(channels):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(2)
        out.setframerate(44100)
        out.writeframes(b"\x17\x00\x9b\x01" * 100 * channels)
    return buffer.getvalue()


def write_release(folder):
    with zipfile.ZipFile(folder / source.AUDIO, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("private/", b"")
        archive.writestr("private/secret-a.wav", wav(1))
        archive.writestr("private/secret-b.wav", wav(2))
        archive.writestr("__MACOSX/private/._secret-b.wav", b"junk")
    with zipfile.ZipFile(folder / source.PARTS, "w") as archive:
        archive.writestr("C-SIF/train.txt", "never_identify_a\nnever_identify_b\n")
        archive.writestr("SICV/fold_2.csv", "speaker;fold\nnever_identify_a;2\n")
    (folder / source.METADATA).write_bytes(
        b"\xef\xbb\xbfWAV-file;Speaker;private;Score\r\n"
        b"secret-a.wav;never_identify_a;special;not_a_number\r\n"
        b'secret-b.wav;never_identify_b;"two;fields";secret_rating\r\n'
    )
    return {
        name: hashlib.md5((folder / name).read_bytes(), usedforsecurity=False).hexdigest()
        for name in source.LIMITS
    }


class InspectionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.pins = write_release(self.folder)

    def inspect(self):
        return source.inspect_release(self.folder, self.pins, source.spec()["reference_audit"])

    def test_no_pii_or_target_fields_and_both_reference_denominators(self):
        report = self.inspect()
        for token in ("secret", "never_identify", "special", "not_a_number", "two;fields", "private"):
            self.assertNotIn(token, json.dumps(report))
        meta = report["metadata"]
        self.assertEqual(meta["header_allowlist"], ["wavfile", "speaker", None, "score"])
        self.assertEqual(meta["after_likely_header"], 2)
        self.assertEqual(meta["width_counts"], {"4": 3})
        self.assertEqual(report["delta_from_published_count"], {
            "912": {"metadata": -910, "wav": -910},
            "916": {"metadata": -914, "wav": -914},
        })
        self.assertEqual(report["partitions"]["payloads"], 2)
        self.assertEqual(report["audio"]["administrative"], {"directories": 1, "apple_metadata": 1})
        self.assertEqual(report["audio"]["format_rate_channels_bits_count"], [
            [1, 44100, 1, 16, 1], [1, 44100, 2, 16, 1],
        ])
        for filename, receipt in report["files"].items():
            self.assertEqual(receipt["sha256"], common.digest(self.folder / filename))
        self.assertEqual(report["status"], "hold_for_explicit_schema_binding")

    def test_headerless_records_do_not_turn_into_disclosed_headers(self):
        raw = b"person101,apology_q,0.375,data\nperson501,apology_t,0.999,secret\n"
        summary = source.layout(raw)
        self.assertIsNone(summary["header_allowlist"])
        self.assertIsNone(summary["after_likely_header"])
        self.assertEqual(summary["nonblank_records"], 2)
        self.assertNotIn("0.375", json.dumps(summary))

    def test_every_release_file_is_checked(self):
        for name in self.pins:
            with self.subTest(name=name):
                saved = self.pins[name]
                self.pins[name] = "0" * 32
                with self.assertRaisesRegex(ValueError, "publisher digest"):
                    self.inspect()
                self.pins[name] = saved

    def test_rejects_duplicates_traversal_and_links(self):
        link = zipfile.ZipInfo("alias")
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        for other in ("A.WAV", "../private.wav", "/private.wav", "a\\b.wav", link):
            with self.subTest(other=other):
                with zipfile.ZipFile(io.BytesIO(), "w") as archive:
                    archive.writestr("a.wav", b"first")
                    archive.writestr(other, b"second")
                    with self.assertRaises(ValueError):
                        source.members(archive, True)

    def test_wav_header_only(self):
        raw = wav(2)
        stream = io.BytesIO(raw)
        self.assertEqual(source.wav_header(stream, len(raw)), ((1, 44100, 2, 16), 200))
        self.assertEqual(stream.tell(), 44)
        with self.assertRaises(ValueError):
            source.wav_header(io.BytesIO(raw), len(raw) - 1)

    def test_first_artifact_is_immutable(self):
        path = self.folder / "lock"
        stamp = common.store_once(path, b"original")
        self.assertEqual(common.store_once(path, b"original"), stamp)
        with self.assertRaises(ValueError):
            common.store_once(path, b"replacement")
        self.assertEqual(path.read_bytes(), b"original")
        self.assertEqual(path.stat().st_mode & 0o077, 0)

    def test_registration_consistency(self):
        data = source.spec()
        self.assertEqual(set(data["release"]["md5"]), set(source.LIMITS))
        ref = data["reference_audit"]
        self.assertEqual(sum(ref["utterances_section_2_3"]), 912)
        self.assertEqual(sum(ref["release_and_section_2_5_positive_negative"]), 916)
        for family in ("CSIF", "SICV"):
            self.assertEqual(sum(ref[family]["clips"]), 912)
            self.assertEqual(sum(ref[family]["speakers"]), 32)
