from __future__ import annotations

import runpy
import sysconfig
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from adaptive_s2s.note_asr import BoundedMel, NoteASR

SOURCE = Path(sysconfig.get_path("purelib")) / "faster_whisper/feature_extractor.py"
FeatureExtractor = runpy.run_path(str(SOURCE))["FeatureExtractor"]


def signal(n, seed=703):
    return np.random.default_rng(seed).uniform(-0.95, 0.95, size=n).astype(np.float32)


class MelParity(unittest.TestCase):
    def compare(self, audio, *, mels=80):
        original = FeatureExtractor(feature_size=mels)
        reference = original(audio)
        bounded = BoundedMel(original)
        bounded.block_frames = 256
        actual = bounded(audio)
        self.assertEqual(actual.shape, reference.shape)
        self.assertEqual(actual.dtype, reference.dtype)
        self.assertTrue(np.array_equal(actual.view("u4"), reference.view("u4")))
        return actual

    def test_short_and_empty(self):
        for size in (0, 1, 159, 160, 161, 199, 200, 201, 400, 16000):
            with self.subTest(size=size):
                self.compare(signal(size))

    def test_frame_edges_and_partial_last_hop(self):
        for frames, residual in (
            (255, 0),
            (256, 159),
            (257, 0),
            (259, 1),
            (288, 119),
            (381, 121),
            (512, 159),
            (513, 19),
        ):
            with self.subTest(frames=frames, residual=residual):
                self.compare(signal((frames - 1) * 160 + residual))

    def test_loud_tail_controls_early_silence(self):
        audio = np.zeros(160 * 571 + 143, dtype=np.float32)
        audio[-1100:] = signal(1100)
        result = self.compare(audio)
        self.assertTrue(np.all(result[:, 0] == result.min()))
        self.assertAlmostEqual(float(result.max() - result.min()), 2, places=6)

    def test_overlap_and_edges(self):
        audio = np.zeros(160 * 767, dtype=np.float32)
        audio[[0, 17, 199, 160 * 256 - 1, 160 * 256, 160 * 256 + 199, -161, -1]] = 0.75
        self.compare(audio)

    def test_read_only_strided_waveform(self):
        audio = signal(160 * 641)[::-2]
        audio.flags.writeable = False
        self.compare(audio, mels=128)

    def test_fixed_upper_bound_on_each_fft(self):
        source = FeatureExtractor()
        audio = signal(160 * 4339)
        with patch.object(source, "stft", wraps=source.stft) as calls:
            actual = BoundedMel(source)(audio)
        self.assertGreaterEqual(calls.call_count, 3)
        self.assertLessEqual(max(c.args[0].size for c in calls.call_args_list), 160 * 2048 + 400)
        self.assertEqual(actual.shape, (80, 4340))


class NoteIntegration(unittest.TestCase):
    def test_no_model_on_construction(self):
        self.assertIsNone(NoteASR()._model)


if __name__ == "__main__":
    unittest.main()
