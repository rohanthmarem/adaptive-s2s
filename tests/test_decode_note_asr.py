from __future__ import annotations

import runpy
import sys
import sysconfig
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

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

    def test_silence_and_normalization_floor(self):
        silence = self.compare(np.zeros(757 * 160, dtype=np.float32))
        self.assertTrue(np.all(silence == np.float32(-1.5)))
        self.compare(signal(521 * 160 + 149) * np.float32(1e-8))

    def test_frames_at_real_block_boundary(self):
        audio = signal(2048 * 160 + 27)
        reference = FeatureExtractor()(audio)
        actual = BoundedMel(FeatureExtractor())(audio)
        self.assertTrue(np.array_equal(actual.view("u4"), reference.view("u4")))

    def test_read_only_strided_waveform(self):
        audio = signal(160 * 641)[::-2]
        audio.flags.writeable = False
        self.compare(audio, mels=128)

    def test_final_hop_uses_zero_padding_before_reflection(self):
        encoder = FeatureExtractor()
        bounded = BoundedMel(encoder)
        bounded.block_frames = 256
        values = signal(519 * 160 + 39).astype(np.float64)
        values[-1] = 1.0
        for padding in (0, 1, 40, 120, 121, 160, 199, 200, 201):
            with self.subTest(padding=padding):
                reference = encoder(values, padding=padding)
                result = bounded(values, padding=padding)
                self.assertTrue(np.array_equal(result.view("u4"), reference.view("u4")))

    def test_explicit_chunk_length_preserves_extractor_state(self):
        source = FeatureExtractor()
        bounded = BoundedMel(source)
        bounded.block_frames = 256
        audio = signal(513 * 160 + 41)
        reference = FeatureExtractor()(audio, chunk_length=12)
        result = bounded(audio, chunk_length=12)
        self.assertTrue(np.array_equal(result.view("u4"), reference.view("u4")))
        self.assertEqual((bounded.n_samples, bounded.nb_max_frames), (12 * 16000, 1200))

    def test_fixed_upper_bound_on_each_fft(self):
        source = FeatureExtractor()
        audio = signal(160 * 4339)
        with patch.object(source, "stft", wraps=source.stft) as calls:
            actual = BoundedMel(source)(audio)
        self.assertGreaterEqual(calls.call_count, 3)
        self.assertLessEqual(max(c.args[0].size for c in calls.call_args_list), 160 * 2048 + 400)
        self.assertEqual(actual.shape, (80, 4340))


class NoteIntegration(unittest.TestCase):
    def test_cached_model_loading_and_original_transcript_contract(self):
        one = SimpleNamespace(word=" heard ", start=0.13, end=0.32, probability=0.875)
        segment = SimpleNamespace(text=" heard ", words=[one])
        raw = FeatureExtractor()
        model = SimpleNamespace(transcribe=Mock(return_value=([segment], None)), feature_extractor=raw)
        factory = Mock(return_value=model)
        modules = {
            "faster_whisper": SimpleNamespace(WhisperModel=factory),
            "faster_whisper.utils": SimpleNamespace(_MODELS={"base.en": "pinned"}),
        }
        with (
            patch.dict(sys.modules, modules),
            patch("adaptive_s2s.note_asr.cached_model_path", return_value="cache") as cached,
        ):
            asr = NoteASR()
            expected = asr.transcribe(np.zeros(160))
            self.assertEqual(expected, asr.transcribe(np.zeros(160)))
        factory.assert_called_once_with("cache", device="cpu", compute_type="int8", local_files_only=True)
        cached.assert_called_once_with("pinned")
        self.assertEqual(expected.text, "heard")
        self.assertEqual([w.prob for w in expected.words], [0.875])
        self.assertEqual([(w.text, w.start, w.end) for w in expected.words], [("heard", 0.13, 0.32)])
        self.assertIs(model.feature_extractor.extractor, raw)
        self.assertEqual(model.feature_extractor.nb_max_frames, 3000)
        self.assertEqual(model.transcribe.call_count, 2)
        self.assertEqual(model.transcribe.call_args.args[0].dtype, np.float32)
        self.assertEqual(
            model.transcribe.call_args.kwargs,
            {
                "word_timestamps": True,
                "beam_size": 5,
                "temperature": 0.0,
                "language": "en",
                "condition_on_previous_text": False,
            },
        )

    def test_no_model_on_construction(self):
        self.assertIsNone(NoteASR()._model)


if __name__ == "__main__":
    unittest.main()
