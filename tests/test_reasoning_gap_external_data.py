import base64
import contextlib
import io
import json
import runpy
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from reasoning_gap_external_clock import audit_clock, runs
from reasoning_gap_external_data import ROOT, wave_data


def riff(channels=1, count=16):
    descriptor = struct.pack("<HHIIHH", 1, channels, 16000, 32000, 2, 16)
    encoded = struct.pack("<4sI", b"fmt ", len(descriptor)) + descriptor
    samples = struct.pack("<4sI", b"data", count) + bytes(count)
    chunks = b"WAVE" + encoded + b"JUNK\x01\x00\x00\x00X\x00" + samples
    return struct.pack("<4sI", b"RIFF", len(chunks)) + chunks


class InputChecks(unittest.TestCase):
    def test_distinct_runs_require_seven_quiet_frames_and_adjacency_for_sustain(self):
        activity = [0.4, 0.8, 0.4, 0, 0.4, 0.8] + [0] * 7 + [0.8] * 4 + [0] * 7
        self.assertEqual(runs(activity), [(2, 6, 3, 7), (14, 17, 4, 7)])
        self.assertEqual(runs([0] * 7), [])

    def test_independent_clock_rejects_future_audio_and_missing_timeout(self):
        clip = SimpleNamespace(samples=8 * 512, rate=16000)
        track = [1] * 4 + [0] * 132
        gate = {
            "packets": 136,
            "ticks": 54,
            "stops": [4],
            "limits": [132],
            "vad": base64.b64encode(struct.pack("<136f", *track)).decode(),
            "waits": {"short": [31], "fixed_608": [19]},
            "releases_ms": {"short": [1120], "fixed_608": [736]},
        }
        smart = {
            "first_checks": [11],
            "matched_p": [0.1],
            "smart_calls": [[4, i, 0, 0.1] for i in range(11, 100, 4)],
            "waits": {"smart_once": [94]},
            "releases_ms": {"smart": [3168], "smart_once": [3136]},
        }
        check = audit_clock(clip, gate, smart)
        self.assertEqual(check["verified_smart_calls"], 23)
        with self.assertRaises(ValueError):
            audit_clock(clip, gate, smart | {"smart_calls": smart["smart_calls"][:-1]})
        with self.assertRaises(ValueError):
            audit_clock(clip, gate | {"ticks": 55}, smart)
        with self.assertRaises(ValueError):
            audit_clock(clip, gate | {"limits": [133]}, smart)

    def test_wav_has_a_single_unambiguous_complete_channel(self):
        rate, n, data = wave_data(riff())
        self.assertEqual((rate, n, bytes(data)), (16000, 8, bytes(16)))
        for invalid in [riff(2), riff(count=0), riff()[:-1], riff() + b"bad"]:
            with self.assertRaises(ValueError):
                wave_data(invalid)

    def test_original_tor_uses_output_chunks_not_input_timestamps(self):
        path = (
            ROOT
            / "third_party/Full-Duplex-Bench/v1_v1.5/evaluation/eval_pause_handling.py"
        )
        with patch.dict(
            sys.modules, tqdm=SimpleNamespace(tqdm=lambda rows, **kw: rows)
        ):
            evaluate = runpy.run_path(str(path))["eval_pause_handling"]
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "1"
            folder.mkdir()
            for expected, times in [
                (0, []),
                (0, [(8.0, 8.999)] * 3),
                (1, [(8.0, 8.01)] * 4),
                (1, [(8.0, 9.0)]),
                (0, [(8.0, 8.5), (8.75, None)]),
                (1, [(8.0, 8.5), (9.0, None)]),
            ]:
                file = folder / "take_output.json"
                file.write_text(
                    json.dumps({"chunks": [{"timestamp": t} for t in times]})
                )
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    evaluate(temp)
                self.assertIn(f"Average take turn:  {expected}.0", output.getvalue())
