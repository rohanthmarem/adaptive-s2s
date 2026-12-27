from __future__ import annotations

import hashlib
import sys
import tempfile
import unittest
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from decode_live_asr_gamma import exposure, sources


class ExposureChecks(unittest.TestCase):
    def test_pcm_identity_is_preserved_between_different_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "x.wav"
            with wave.open(str(p), "wb") as out:
                out.setnchannels(1)
                out.setsampwidth(2)
                out.setframerate(16000)
                out.writeframes(b"\x00\x01" * 64000)
            q = p.with_name("renamed.wav")
            q.write_bytes(p.read_bytes() + b"trailing_metadata")
            x, y = map(sources.fingerprint, [p, q])
            self.assertNotEqual(x["sha256"], y["sha256"])
            self.assertEqual(x["pcm"], y["pcm"])
            self.assertEqual(x["sha256"], hashlib.sha256(p.read_bytes()).hexdigest())
            self.assertEqual(x["pcm"], hashlib.sha256(b"\x00\x01" * 64000).hexdigest())
            data = {"a": x, "b": y}
            examples = [{"meeting": "a", "start": 1000, "stop": 5000, "speaker": "s"}]
            known = [
                {"meeting": "b", "start": first, "stop": last, "speakers": ["s"]}
                for first, last in [(0, 2000), (1100, 3000), (4000, 6000)]
            ]
            stats = exposure.coverage(data, examples, known)
            self.assertEqual(stats["shared_meeting_ids"], 0)
            self.assertEqual(stats["same_recording_meetings"], 1)
            self.assertEqual(stats["shared_actors"], 1)
            self.assertEqual(stats["overlapping_samples"], 3000)
            self.assertEqual(stats["overlapping_seconds"], 3000 / 16000)

    def test_interval_intersection_and_adjacent_boundaries(self):
        self.assertEqual(exposure.union([(2, 4), (1, 3), (3, 4), (10, 11)]), [(1, 4), (10, 11)])
        self.assertEqual(exposure.intersect(4, 10, [(1, 4), (10, 11)]), 0)
        self.assertEqual(exposure.intersect(3, 9, [(1, 4), (6, 7)]), 2)
        with self.assertRaises(ValueError):
            exposure.union([(8, 8)])

    def test_preregistration_reports_both_sources_of_reuse(self):
        output = exposure.panel.read(exposure.OUT)
        self.assertEqual(output["recordings"], output["unique_pcm"])
        for phase, n, meetings, actors, overlap in [
            ("development", 64, 29, 32, 321.2),
            ("confirmation", 119, 35, 40, 608.25),
        ]:
            total = output["panels"][phase]["all"]
            self.assertEqual((total["clips"], total["meetings"], total["actors"]), (n, meetings, actors))
            events = total["exposure"]
            self.assertEqual(events["gamma20_fit"]["overlapping_samples"], 0)
            self.assertEqual(events["gamma20_selection"]["overlapping_samples"], 0)
            self.assertEqual(events["gamma232_ssl"]["overlapping_seconds"], overlap)
            self.assertEqual(events["any"]["overlapping_clips"], n)
