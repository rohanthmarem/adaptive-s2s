import sys
import unittest
from io import BytesIO
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from reasoning_gap_features import (
    energy_errors,
    packed_states,
    raw_features,
    states,
    vad_features,
)
from reasoning_gap_trigger import track


class FeatureTests(unittest.TestCase):
    def test_streaming_graph_alignment_including_packet_edges(self):
        buf = BytesIO()
        hidden = np.arange(1067 * 320, dtype=np.float32).reshape(-1, 320)
        np.savez(buf, hidden=hidden)
        ticks = np.array([1, 12, 512, 513, 1024, 1067])
        np.testing.assert_array_equal(
            packed_states(buf, len(hidden), ticks), hidden[ticks - 1]
        )

    def test_sample_clock_matched_versus_one_hop_shift(self):
        pcm = np.repeat(
            np.array([[0.05, 0.003, 0.11, 0.16]], dtype=np.float32), 320, axis=1
        )
        reference = -25
        energy = []
        for start in (0, 320):
            db = 10 * np.log10(np.mean(np.square(pcm[0, start : start + 640])))
            if db > reference:
                reference = 0.75 * reference + 0.25 * db
            else:
                reference = 0.996 * reference + 0.004 * max(db, -45)
            energy.append(
                np.array([(db - reference + 12) / 12], np.float16).astype(float)
            )
        error = energy_errors(pcm, *energy)
        self.assertLess(error[0, 0], 0.004)
        self.assertGreater(error[0, 1], 0.04)

    def test_later_speech_and_cancellation_have_no_feature_path(self):
        active = [0] * 18 + [0.8] * 5
        early = active + [0] * 30
        late = active + [0.19] * 7 + [0.55] * 5 + [0] * 18
        xs = []
        for p in (early, late):
            events, limits, mask = track(p)
            xs.append(vad_features(p, mask, events)[0])
            self.assertEqual(events[0].stop, 23)
            self.assertEqual(events[0].tick, 9)
            self.assertEqual(limits[0], 30 if p is early else 7)
        np.testing.assert_array_equal(*xs)

    def test_state_and_delay_cutoffs(self):
        data = np.arange(90, dtype=np.float32)[:, None]
        ticks = np.array([1, 10, 25, 63, 64, 65])
        result = states(data, ticks, "small")
        self.assertEqual(result["small"].ravel().tolist(), [0, 9, 24, 62, 63, 64])
        self.assertEqual(result["shift"].ravel().tolist(), [0, 0, 0, 0, 0, 1])
        self.assertEqual(result["past"].ravel().tolist(), [0, 0, 7, 45, 46, 47])
        data[ticks[-1] :] = np.nan
        for name, fields in states(data, ticks, "small").items():
            np.testing.assert_array_equal(result[name], fields)

    def test_raw_history_ends_at_full_tick_and_never_wraps(self):
        data = np.repeat(np.arange(49, dtype=np.float32)[:, None], 42, axis=1)
        data[40:] = np.nan
        raw = raw_features(data, np.array([1, 2, 10]))
        self.assertEqual(raw.shape, (3, 84))
        self.assertEqual(raw[:, 0].tolist(), [1.5, 3.5, 35.5])
        self.assertEqual(raw[:, 42].tolist(), [0.0, 0.0, 23.5])

    def test_disallow_incomplete_state_window(self):
        with self.assertRaisesRegex(ValueError, "Invalid state range"):
            states(np.zeros((4, 1)), np.array([0, 4]), "small")
        with self.assertRaisesRegex(ValueError, "Invalid frame"):
            raw_features(np.zeros((15, 42)), np.array([4]))
