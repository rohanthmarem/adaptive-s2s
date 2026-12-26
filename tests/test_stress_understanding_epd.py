import json
import struct
import unittest
from collections import Counter

from scripts.stress_understanding_epd import (
    EPD,
    ROOT,
    anonymous_wave,
    chunk,
    contrast,
    letters,
    make_rows,
    recording,
)
from scripts.stress_understanding_source import sha


def example(fmt=1, value=1):
    size = 2 if fmt == 1 else 4
    kind = "h" if fmt == 1 else "f"
    frames = struct.pack("<" + kind, value) * 4410
    meta = chunk(b"LIST", b"speaker and answer")
    header = chunk(b"fmt ", struct.pack("<HHIIHH", fmt, 1, 44100, 44100 * size, size, size * 8))
    return chunk(b"RIFF", b"WAVE" + header + meta + chunk(b"data", frames)), frames


class ReleaseTests(unittest.TestCase):
    def test_anonymous_audio_keeps_signal_bytes(self):
        for fmt in (1, 3):
            raw, samples = example(fmt)
            output, digest, frames, bits = anonymous_wave(raw)
            self.assertNotIn(b"speaker", output)
            self.assertTrue(output.endswith(samples))
            self.assertEqual((digest, frames, bits), (sha(samples), 4410, 16 if fmt == 1 else 32))
            self.assertEqual(anonymous_wave(output)[0], output)

    def test_corrupt_and_nonfinite_inputs(self):
        for raw in [example(3, float("nan"))[0], example()[0][:-1], example(1, 0)[0], example(2)[0]]:
            with self.assertRaises(ValueError):
                anonymous_wave(raw)

    def test_ambiguous_audio_is_quarantined(self):
        self.assertEqual(recording("M04focus/focus26_eary.wav", "M04"), (26, None))
        self.assertEqual(recording("M04focus/focus2_late.wav", "M04"), (2, 1))
        self.assertEqual(recording("F16focus/F16_focus20_word1.wav", "F16"), (20, 0))
        for path in (
            "../F16_focus20_word1.wav",
            "F16focus/F16_focus20_word3.wav",
            "M04focus/focus27_eary.wav",
        ):
            with self.assertRaises(ValueError):
                recording(path, path[:3])

    def test_pair_construction_never_repairs_words(self):
        first = ["She’ll go", "BY", "bus", "instead of", "on a bus"]
        second = ["She'll go", "by", "BUS", "instead of", "by bike"]
        parsed = contrast([first, second])
        self.assertEqual(parsed["text"], "she'll go by bus")
        self.assertEqual(parsed["positions"], [[2], [3]])
        self.assertFalse(parsed["exact"])
        self.assertTrue(parsed["single"])
        second[0] = "She won't go"
        self.assertIsNone(contrast([first, second]))
        self.assertEqual(letters("He’ll GO, NOW!"), letters("he'll go now"))

    def test_answers_and_speaker_are_separate(self):
        first = ["I left", "MY", "travel pass", "but found", "your travel pass"]
        second = ["I left", "my", "TRAVEL PASS", "but found", "my wallet"]
        entry = contrast([first, second])
        rows = [make_rows(ROOT / "opaque.wav", "S01", i, entry, "ab" * 32) for i in (0, 1)]
        self.assertEqual(rows[0][:3], rows[1][:3])
        self.assertEqual(set(rows[0][0]), {"id", "path", "sha256"})
        self.assertEqual(set(rows[0][1]), {"id", "text"})
        self.assertEqual({r[3]["label"] for r in rows}, {0, 1})
        self.assertEqual(rows[1][3]["positions"], [3, 4])
        self.assertFalse(entry["single"])

    @unittest.skipUnless((EPD / "manifest.jsonl").exists(), "Optional held corpus missing")
    def test_local_manifest_and_text_only(self):
        def read(name):
            return list(map(json.loads, (EPD / name).read_bytes().splitlines()))

        wave, neutral = read("manifest.jsonl"), read("neutral.jsonl")
        self.assertEqual(len({r["id"] for r in wave}), 550)
        self.assertEqual([r["id"] for r in wave], sorted(r["id"] for r in neutral))
        self.assertEqual(Counter(Counter(n["text"] for n in neutral).values()), {12: 45, 10: 1})
        for a, b in zip(wave, neutral, strict=True):
            self.assertEqual(set(a), {"id", "path", "sha256"})
            self.assertEqual(set(b), {"id", "text"})
            self.assertEqual(a["id"], b["id"])
            self.assertEqual(sha((ROOT / a["path"]).read_bytes()), a["sha256"])
            self.assertEqual(a["sha256"][:24], a["id"])
