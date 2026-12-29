from __future__ import annotations

import json
import unittest

from scripts import decode_d18_inputs as inputs
from scripts.decode_d18_pilot_guard import Refused
from scripts.decode_d18_shadow_contract import digest


def entry(site, i, split="train"):
    name = site + str(i)
    return {
        "split": split, "meeting": name, "samples": 32768,
        "audio_sha256": digest(name), "speakers": {"A": name + "_A"},
    }


def metadata(entry, first=0, stop=16384):
    return {
        "recording": entry["audio_sha256"], "site": entry["meeting"][:2], "start": first, "stop": stop,
        "actor": digest(["ami", entry["speakers"]["A"]]), "id": digest((first, stop, entry["meeting"])),
    }


class InputsTests(unittest.TestCase):
    def setUp(self):
        self.a, self.b = entry("EN", 1), entry("IN", 2)
        self.unused = entry("IN", 3, "test")
        self.manifest = [self.a, self.b, self.unused]
        self.rows = [metadata(self.a), metadata(self.b)]
        self.signatures = [digest(i) for i in range(36)]

    def test_00_only_requested_training_files(self):
        manifest, chosen = inputs.train_only(self.manifest, self.rows)
        self.assertEqual(set(manifest), {"EN1", "IN2", "IN3"})
        self.assertEqual(set(chosen), {"EN1", "IN2"})
        for key, value in (("site", "IN"), ("stop", 32769), ("start", -1), ("actor", "wrong")):
            rows = [self.rows[0] | {key: value}, self.rows[1]]
            with self.subTest(key=key), self.assertRaises(Refused):
                inputs.train_only(self.manifest, rows)

    def test_01_reused_source_under_another_name(self):
        self.unused["audio_sha256"] = self.b["audio_sha256"]
        with self.assertRaises(Refused):
            inputs.train_only(self.manifest, self.rows)

    def test_02_nontraining_actor_or_file(self):
        self.unused["speakers"] = dict(self.b["speakers"])
        with self.assertRaises(Refused):
            inputs.train_only(self.manifest, self.rows)
        self.unused["speakers"] = {"A": "other"}
        with self.assertRaises(Refused):
            inputs.train_only(self.manifest, [metadata(self.unused)])

    def test_03_read_only_prior_pcm_hashes(self):
        raw = json.dumps([{"pcm": v, "words": [["private", 40, 70]]} for v in self.signatures]).encode()
        self.assertEqual(inputs.witness_hashes(raw, digest(self.signatures)), set(self.signatures))
        with self.assertRaises(Refused):
            inputs.witness_hashes(raw, digest(self.signatures[::-1]))
        with self.assertRaises(Refused):
            inputs.witness_hashes(raw.replace(self.signatures[1].encode(), self.signatures[0].encode()), digest(self.signatures))

    def test_04_aliased_pcm_rejected_even_if_file_bytes_differ(self):
        known = set()
        recording = {
            "pcm": digest("shared"), "sha256": self.a["audio_sha256"], "channels": 1, "frames": self.a["samples"],
        }
        inputs.recording(self.a, recording, known)
        with self.assertRaises(Refused):
            inputs.recording(self.b, recording | {"sha256": self.b["audio_sha256"]}, known)

    def test_05_stereo_truncated_or_different_recording(self):
        recording = {
            "pcm": digest("ok"), "sha256": self.a["audio_sha256"], "frames": self.a["samples"], "channels": 1,
        }
        for key, value in (("sha256", digest("bad")), ("frames", 4), ("channels", 2), ("pcm", None)):
            with self.assertRaises(Refused):
                inputs.recording(self.a, recording | {key: value}, set())

    def test_06_half_open_union_and_aliased_tracks(self):
        row = self.rows[0]
        second = metadata(self.a, 16384, 32768)
        source = row["recording"]
        actors = self.a["speakers"].values()
        result = inputs.coverage([row, second], [(source, 1024, 4096, actors), (source, 2048, 16384, actors)])
        self.assertEqual(result["overlapping_samples"], 15360)
        self.assertEqual(result["overlapping_s"], 0.96)
        self.assertEqual(result["overlapping_windows"], 1)
        self.assertEqual(result["overlapping_actors"], 1)
        self.assertEqual(result["shared_recordings"], 1)
        self.assertEqual(result["shared_speakers"], 1)
        self.assertEqual(result["overlapping_recordings"], 1)
        other = inputs.coverage(self.rows, [(source, 16384, 32768, actors)])
        self.assertEqual(other["overlapping_samples"], 0)
        self.assertEqual(other["shared_recordings"], 1)

    def test_07_cross_block_pcm_seals_and_reordering(self):
        sampled = [("A", [{"id": r["id"]} for r in self.rows], [b"a", b"b"])]
        first = inputs.block_seal(*sampled[0])
        self.assertNotEqual(first, inputs.block_seal("A", self.rows, [b"b", b"a"]))
        self.assertNotEqual(first, inputs.block_seal("A", self.rows[::-1], [b"a", b"b"]))
        self.assertNotEqual(first, inputs.block_seal("B", self.rows, [b"a", b"b"]))
        with self.assertRaises(Refused):
            inputs.block_seal("A", self.rows, [b"a", b"a"])

    def test_08_no_ml_or_private_source_work_in_setup(self):
        for stage in ("preparation", "synthetic"):
            gate = inputs.Scope(stage)
            for module in ("torch", "mlx.core", "onnxruntime", "transformers"):
                with self.subTest(module=module), self.assertRaises(Refused):
                    gate("import", (module,))
            with self.assertRaises(Refused):
                gate("subprocess.Popen", ("python",))
            with self.assertRaises(Refused):
                gate("open", ("out/decode/other/private.json", "r", 0))
            with self.assertRaises(Refused):
                gate("open", ("data/conversation/ami_scenario/turns/held.jsonl", "r", 0))
            with self.assertRaises(PermissionError):
                gate("socket.connect", ())

    def test_09_media_gate_checks_only_explicit_recordings(self):
        gate = inputs.Scope("preparation")
        for path in (
            "data/conversation/audio/IN3.Mix-Headset.wav", "data/conversation/icsi/part.json",
            "records/hCRC/traces.json", "other/Map-Task.wav", "out/decode/anything.pt",
        ):
            with self.assertRaises(Refused):
                gate("open", (path, "r", 0))
        gate.allow_wave("data/conversation/audio/EN1.Mix-Headset.wav")
        gate("open", ("data/conversation/audio/EN1.Mix-Headset.wav", "r", 0))
        with self.assertRaises(Refused):
            gate("open", ("data/conversation/audio/EN1.Mix-Headset.wav", "w", 1))
        synthetic = inputs.Scope("synthetic")
        for path in ("out/input.json", "data/conversation/manifest.json", "x/model.onnx"):
            with self.assertRaises(Refused):
                synthetic("open", (path, "r", 0))
