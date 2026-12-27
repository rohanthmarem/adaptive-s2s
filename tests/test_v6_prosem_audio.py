import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from scripts import v6_prosem_audio as audio


def recording(n, channels=1, rate=44100):
    t = np.arange(n) / rate
    samples = 0.2 * np.cos(t * 440 * 2 * np.pi)
    out = io.BytesIO()
    sf.write(out, np.tile(samples[:, None], (1, channels)), rate, format="WAV")
    return out.getvalue()


class ProsemFrameTests(unittest.TestCase):
    def test_real_tail_is_retained(self):
        x, n, rate = audio.decode(recording(44101))
        self.assertEqual((n, rate), (16000, 44100))
        self.assertEqual(x.shape, (13 * 1280,))
        self.assertGreater(abs(x[n-1]), 0)
        np.testing.assert_array_equal(x[n:], 0)

    def test_wrong_channels_and_short_samples_are_rejected(self):
        for blob in [recording(22050, 2), recording(300)]:
            with self.assertRaises(ValueError):
                audio.decode(blob)

    def test_does_not_precenter_the_next_utterance(self):
        x = np.r_[np.zeros(640), np.ones(320), np.zeros(320)].astype("f")
        stats = audio.nuisance(x, 1200)
        self.assertEqual(len(stats), 5)
        self.assertAlmostEqual(stats[0], 1200 / 16000)
        self.assertAlmostEqual(stats[1], np.sqrt(320 / 1200))
        self.assertAlmostEqual(stats[2], 640 / 1200)
        self.assertAlmostEqual(stats[3], 240 / 1200)
        self.assertAlmostEqual(stats[4], 320 / 1200)

    def test_blind_accepts_no_labels_or_groups(self):
        frame = {
            "keys": np.array(["a" * 64, "c" * 64]),
            "frames": np.zeros((12, 42), "f"),
            "lengths": np.array([4, 8]),
        }
        audio.validate(frame, frame["keys"], "test")
        labeled = {**frame, "labels": np.array([0, 1]), "groups": np.array(["b"*64] * 2)}
        audio.validate(labeled, frame["keys"], "dev")
        for bad in [
            labeled,
            {**frame, "lengths": np.array([3, 9])},
            {**frame, "lengths": np.array([4, 4])},
            {**frame, "frames": np.full((12, 42), np.nan, "f")},
            {**frame, "keys": frame["keys"][::-1]},
        ]:
            with self.assertRaises(ValueError):
                audio.validate(bad, frame["keys"], "test")

    def test_changed_artifact_cannot_be_used(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "features.npz"
            archive = {"x": np.array([2, 0, 4])}
            sha = audio.publish(path, archive)
            np.testing.assert_array_equal(audio.load(path, sha)["x"], archive["x"])
            path.write_bytes(path.read_bytes() + b"x")
            with self.assertRaises(ValueError):
                audio.load(path, sha)
