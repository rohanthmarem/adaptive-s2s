import io
import os
import tarfile
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from scripts.reasoning_direct_store import read, sha
from scripts.reasoning_styletalk_audio import (
    DESIGN, allowlist, cache_members, index_members, key_for, logical_path, pcm, seal, summary,
)
from scripts.reasoning_styletalk_stage import enforce, window


def audio(samples=b"\x01\x02" * 160):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setparams((1, 2, 16000, 0, "NONE", ""))
        writer.writeframes(samples)
    return buffer.getvalue()


def archive(entries):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as stream:
        for name, value in entries:
            info = tarfile.TarInfo(name)
            if value not in (tarfile.LNKTYPE, tarfile.SYMTYPE, tarfile.FIFOTYPE):
                info.size = len(value)
                stream.addfile(info, io.BytesIO(value))
            else:
                info.type = value
                info.linkname = "elsewhere"
                stream.addfile(info)
    buffer.seek(0)
    return buffer


class TestReader(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.policy = read(DESIGN)["limits"]
        self.payload = b"other,curr_audio_id,unrelated\nignored,a.wav,ignored\n"
        self.wanted = allowlist(self.payload, 1)

    def test_opaque_current_files_only(self):
        stream = archive([("elsewhere/extra.wav", b"x" * 90), ("audio/train/a.wav", audio()),
                          ("audio/train/omitted.wav", b"y" * 50000)])
        with patch.object(tarfile.TarFile, "extractfile", side_effect=AssertionError):
            selected = index_members(stream, self.wanted, self.policy)
        original = tarfile.TarFile.extractfile
        opened = []

        def track(archive_file, member):
            opened.append(member.name)
            return original(archive_file, member)

        with patch.object(tarfile.TarFile, "extractfile", track):
            records = cache_members(stream, self.wanted, selected, self.policy, self.root)
        self.assertEqual(opened, ["audio/train/a.wav"])
        key = key_for("a.wav")
        self.assertEqual(set(records), {key})
        self.assertEqual([p.name for p in self.root.iterdir()], [key + ".pcm"])
        self.assertEqual((self.root / (key + ".pcm")).read_bytes(), b"\x01\x02" * 160)
        self.assertEqual(summary(records)["distinct_pcm"], 1)

    def test_unsafe_names(self):
        for value in ("", "/absolute", ".", "../name.wav", "tr/../name.wav", "a\\b", "x:y", "x\0y"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                logical_path(value)

    def test_source_allowlist_has_exact_role_and_count(self):
        for data in (b"other\nx.wav\n", self.payload + b"x,dir/a.wav,x\n",
                     self.payload.replace(b"a.wav", b"a.txt"), self.payload.replace(b"a.wav", b"../a.wav"),
                     b"curr_audio_id,curr_audio_id\na.wav,a.wav\n"):
            with self.subTest(data=data), self.assertRaises(ValueError):
                allowlist(data, 1)
        with self.assertRaisesRegex(ValueError, "train_count"):
            allowlist(self.payload, 2)

    def test_paths_cannot_escape_scope(self):
        for name in ("eval/a.wav", "response/a.wav", "/a.wav", "../a.wav", "train/../a.wav", "other/a.wav"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                index_members(archive([(name, audio())]), self.wanted, self.policy)

    def test_nested_annotation_requires_exact_suffix(self):
        target = allowlist(self.payload.replace(b"a.wav", b"train/a.wav"), 1)
        with self.assertRaisesRegex(ValueError, "missing_train_member"):
            index_members(archive([("a.wav", audio())]), target, self.policy)

    def test_reused_filenames_require_distinct_whole_ids(self):
        wanted = allowlist(b"curr_audio_id\nfirst/1.wav\nsecond/1.wav\n", 2)
        source = archive([("audio/train/second/1.wav", audio()), ("omit/1.wav", b"skip"),
                          ("audio/train/first/1.wav", audio(b"ab" * 20))])
        selected = index_members(source, wanted, self.policy)
        self.assertEqual(set(selected), {key_for("first/1.wav"), key_for("second/1.wav")})
        records = cache_members(source, wanted, selected, self.policy, self.root)
        self.assertNotEqual(records[key_for("first/1.wav")]["sha256"], records[key_for("second/1.wav")]["sha256"])

    def test_reject_aliasing_prefix_and_suffix(self):
        wanted = allowlist(b"curr_audio_id\ntrain/a.wav\na.wav\n", 2)
        with self.assertRaisesRegex(ValueError, "ambiguous_member"):
            index_members(archive([("train/a.wav", audio())]), wanted, self.policy)

    def test_exact_directory_spelling(self):
        wanted = allowlist(b"curr_audio_id\nvoice/a.wav\n", 1)
        for path in ("a.wav", "voice//a.wav", "voice/./a.wav", "VOICE/a.wav", "x/voice/a.wav",
                     "audio/../voice/a.wav", "audio/eval/voice/a.wav", "train/train/voice/a.wav"):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "missing_train_member"):
                index_members(archive([(path, audio())]), wanted, self.policy)

    def test_reject_ambiguous_current_ids(self):
        for name in ("a//b.wav", "./x.wav", "dir/./x.wav", "eval/r.wav", "a/res/1.wav", " a.wav"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                allowlist(("curr_audio_id\n" + name + "\n").encode(), 1)
        with self.assertRaisesRegex(ValueError, "ambiguous_id"):
            allowlist(b"curr_audio_id\nx/a.wav\nx/a.wav\n", 2)

    def test_duplicate_and_missing_before_open(self):
        for rows in [[("x.wav", audio())], [("a.wav", audio()), ("train/a.wav", audio())]]:
            with self.subTest(n=len(rows)), self.assertRaises(ValueError), patch.object(
                tarfile.TarFile, "extractfile", side_effect=AssertionError
            ):
                index_members(archive(rows), self.wanted, self.policy)

    def test_links_are_never_followed(self):
        for kind in (tarfile.LNKTYPE, tarfile.SYMTYPE, tarfile.FIFOTYPE):
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "not_regular"):
                index_members(archive([("a.wav", kind)]), self.wanted, self.policy)

    def test_bounds(self):
        for key, value in (("expanded_bytes", 100), ("member_bytes", 100), ("headers", 0), ("train_bytes", 100)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                index_members(archive([("a.wav", audio())]), self.wanted, self.policy | {key: value})

    def test_header_swap_between_passes(self):
        selected = index_members(archive([("a.wav", audio())]), self.wanted, self.policy)
        with self.assertRaisesRegex(ValueError, "changed_member"):
            cache_members(archive([("audio/a.wav", audio())]), self.wanted, selected, self.policy, self.root)
        self.assertFalse(list(self.root.iterdir()))

    def test_truncated_or_malformed(self):
        for payload in (audio()[:-1], b"bad", audio(b"")):
            with self.subTest(size=len(payload)), self.assertRaises(ValueError):
                pcm(payload, self.policy)

    def test_repeated_pcm_kept_for_quarantine(self):
        info, _ = pcm(audio(), self.policy)
        report = summary({"a": info, "b": info, "c": info | {"rate": 8000}})
        self.assertEqual(report["training_files"], 3)
        self.assertEqual(report["distinct_pcm"], 2)
        self.assertEqual(report["repeated_pcm_rows"], 2)

    def test_seal_enforces_pinned_identity(self):
        path = self.root / "sample"
        path.write_bytes(b"first")
        expected = {"bytes": 5, "sha256": sha(b"first")}
        with path.open("rb") as source:
            self.assertEqual(seal(source, expected)[2], os.fstat(source.fileno()).st_size)
            with self.assertRaisesRegex(ValueError, "archive_size"):
                seal(source, expected | {"bytes": 6})
            with self.assertRaisesRegex(ValueError, "archive_pin"):
                seal(source, expected | {"sha256": sha(b"other")})

    def test_limits(self):
        cfg = read(DESIGN)["schema"]
        start, stop = window(cfg)
        self.assertEqual(stop - start, 90)
        good = [start, True, 8, 1, 0, 0, 250]
        enforce(cfg, *good)
        enforce(cfg, start, False, 7, 1, 0, 0, 250)
        for idx, val in [(0, start - 0.01), (0, stop), (2, 7.999), (3, 2), (4, 0.01), (5, 1), (6, 251)]:
            args = good.copy()
            args[idx] = val
            with self.assertRaises(ValueError):
                enforce(cfg, *args)
