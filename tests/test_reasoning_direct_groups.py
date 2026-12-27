import io
import json
import struct
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from reasoning_direct_asr import cached
from reasoning_direct_data import file_bytes, tree_index, wave_summary, whitelist
from reasoning_direct_groups import allocate, families, project, review_packet
from reasoning_direct_store import Study, digest, parse, protocol, rank, save, sha


def source(name, reader, question, source_id=None):
    return {
        "audio_path": "audio/" + name + ".wav", "reader": reader, "source_id": source_id or name,
        "question": question, "gold_answer": "never_project", "critical_cue": "never_project",
    }


def projected(rows):
    return project(rows, {row["audio_path"] for row in rows})


def review(rows, merge=(), uncertain=()):
    packet = review_packet(rows)
    return {
        "packet_sha256": digest(packet), "reviewed": len(packet),
        "merge": list(merge), "uncertain": list(uncertain),
    }


def waveform():
    target = io.BytesIO()
    with wave.open(target, "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "none"))
        audio.writeframes(b"\x00\x01\x03\x02" * 1000)
    return target.getvalue()


class SourceIntegrity(unittest.TestCase):
    def test_columns_outside_projection_cannot_change_selection(self):
        item = source("a", "r", "How many tomatoes did I keep?")
        clean = whitelist(json.dumps(item).encode())
        altered = whitelist(json.dumps(item | {"gold_answer": "other", "critical_cue": "other"}).encode())
        self.assertEqual(clean, altered)
        self.assertNotIn("never_project", json.dumps(projected(clean)))
        self.assertEqual(set(clean[0]), {"reader", "audio_path", "question", "source_id"})

    def test_source_hash_and_path_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample"
            spec = {"id": "unused", "revision": "fixture"}
            data = b"sample"
            path.write_bytes(data)
            expected = {"size": len(data), "hash_type": "sha256", "hash": sha(data)}
            self.assertEqual(file_bytes(spec, "sample", expected, path), data)
            path.write_bytes(b"edited")
            with self.assertRaises(ValueError):
                file_bytes(spec, "sample", expected, path)
        with self.assertRaises(ValueError):
            tree_index([{"type": "file", "path": "../unsafe.wav"}], {"published_wavs": 1})

    def test_duplicate_pcm_with_different_container(self):
        raw = waveform()
        with_pad = raw + b"JUNK\x02\x00\x00\x00\x00\x00"
        other = b"RIFF" + struct.pack("<I", len(with_pad) - 8) + with_pad[8:]
        a, b = wave_summary(raw), wave_summary(other)
        self.assertEqual(a["pcm_sha256"], b["pcm_sha256"])
        self.assertNotEqual(a["file_sha256"], b["file_sha256"])
        with self.assertRaises(ValueError):
            wave_summary(raw[:-1])

    def test_strict_json_and_immutable_artifacts(self):
        with self.assertRaises(ValueError):
            parse(b'{"id":1,"id":2}')
        with tempfile.TemporaryDirectory() as folder:
            study = Study(Path(folder) / "private", Path(folder) / "public")
            study.seal("one", ["hidden"], {"count": 1})
            self.assertNotIn("hidden", study.public("one").read_text())
            study.seal("two", [], {}, ("one",))
            self.assertEqual(study.load("two", ("one",)), [])
            with self.assertRaises(ValueError):
                save(study.local("two"), ["different"])
            study.public("one").write_text("{}")
            with self.assertRaises(ValueError):
                study.load("two", ("one",))

    def test_cache_does_not_reuse_different_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "asr"
            result = {"text": "two cups", "words": 2, "asr_s": 1.0}
            self.assertEqual(cached(path, {"pcm": "a"}, lambda: result), result)
            self.assertEqual(cached(path, {"pcm": "a"}, lambda: self.fail()), result)
            with self.assertRaises(ValueError):
                cached(path, {"pcm": "b"}, lambda: self.fail())
            path.write_text(path.read_text().replace("cups", "days"))
            with self.assertRaises(ValueError):
                cached(path, {"pcm": "a"}, lambda: self.fail())

    @patch("reasoning_direct_store.committed")
    def test_closed_blind_cannot_open_on_failed_activation(self, _):
        with tempfile.TemporaryDirectory() as folder:
            study = Study(Path(folder) / "private", Path(folder) / "public")
            study.seal("dev_plan", [], {})
            study.seal("dev_prefix", [], {})
            study.seal("dev_predictions", [], {"activation": {"passed": False}}, ("dev_plan", "dev_prefix"))
            with self.assertRaises(ValueError):
                study.admit("blind")
            study.admit("dev")


class FamilyLock(unittest.TestCase):
    def test_source_number_mask_and_audit_links_are_transitive(self):
        rows = projected([
            source("x", 1, "Do I owe thirty bucks after paying ten for the book?"),
            source("y", 2, "Do I owe 40 bucks after paying seven for the book?", "shared"),
            source("z", 3, "How large is this umbrella?", "shared"),
            source("w", 4, "Can you tell me the outstanding bill?"),
        ])
        ids = {r["question"]: r["id"][:12] for r in rows}
        pair = [ids["How large is this umbrella?"], ids["Can you tell me the outstanding bill?"]]
        groups, edges, _ = families(rows, review(rows, [pair]))
        self.assertEqual(len(groups), 1)
        self.assertEqual({k for _, _, why in edges for k in why}, {"source", "masked", "audit"})

    def test_quarantine_across_reader_folds_and_hold_one_reader(self):
        readers = sorted("abcde", key=lambda r: rank("reader", r))
        items = [
            source("u", readers[0], "green bird", "shared"),
            source("v", readers[1], "different text", "shared"),
            source("w", readers[2], "width of the castle"),
            source("x", readers[3], "when do the lights go off"),
            source("y", readers[4], "pinecones near Brentwood"),
        ]
        rows = projected(items)
        settings = protocol()["sampling"]
        outcomes, _, totals = allocate(rows, review(rows), settings)
        self.assertEqual(totals["excluded"], {"cross_fold": 2, "reserve": 1})
        self.assertEqual(totals["selected"], {"blind": 2})
        reverse = projected(list(reversed(items)))
        self.assertEqual(outcomes, allocate(reverse, review(reverse), settings)[0])

    def test_duplicate_paths_and_unreviewed_candidates_stay_out(self):
        source_a = source("a", 1, "Are both boxes here?")
        rows = projected([source_a, source_a, source("other", 1, "How many faucets are broken?")])
        key = next(r["id"][:12] for r in rows if r["path_ok"])
        settings = {"reader_rank_folds": ["dev"], "take_per_reader": {"dev": 4}}
        _, _, info = allocate(rows, review(rows, uncertain=[key]), settings)
        self.assertEqual(info["excluded"], {"path": 2, "uncertain": 1})
        with self.assertRaises(ValueError):
            families(rows, review(rows) | {"reviewed": len(rows) - 1})

    def test_one_per_family_before_reader_quota(self):
        rows = projected([
            source("a", "a", "May I go downtown for lunch?", "a"),
            source("b", "a", "Which cafe is closest?", "a"),
            source("c", "a", "Do these all fit?"),
        ])
        config = {"reader_rank_folds": ["pilot"], "take_per_reader": {"pilot": 1}}
        _, _, totals = allocate(rows, review(rows), config)
        self.assertEqual(totals["selected"], {"pilot": 1})
        self.assertEqual(totals["excluded"], {"same_family": 1, "extra": 1})
