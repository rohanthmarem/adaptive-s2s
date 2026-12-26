import io
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import action_transfer_draft as draft
from action_transfer_stage import fold


def waveform(data):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as w:
        w.setframerate(draft.RATE)
        w.setnchannels(data.shape[1])
        w.setsampwidth(2)
        w.writeframes(data.astype("<i2").tobytes())
    stream.seek(0)
    return wave.open(stream, "rb")


def frames(audio):
    assert len(audio) == 38400
    return np.repeat(audio.reshape(-1, 320).mean(1, keepdims=True), 42, axis=1)


def mark(a=320, b=960, channel=0, speaker=0, act="complete"):
    return [a, b, channel, speaker, act, 33]


class DraftDecisionTest(unittest.TestCase):
    def test_nearest_ms_annotations_keep_strict_observation_horizon(self):
        path = next(
            f"file{j}_seg1_active.json" for j in range(500) if fold(f"file{j}_seg1_active.json") == "train"
        )
        row = {"audio": "a", "annotation": "b", "clip": path}
        samples = 1824 * 48 - 1
        data = {
            **row,
            "rate": draft.RATE,
            "samples": samples,
            "channels": 2,
            "spans": [mark(), mark(1000, 1824, channel=1)],
        }
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "example.wav"
            with patch.object(draft, "audio_path", return_value=base):
                base.with_suffix(".labels").write_text(json.dumps(data))
                counts, _ = draft.outcomes(row, np.array([[0, 1184]]), samples)
                self.assertEqual(counts, {"right_censored": 1})
                data["spans"][1][1] += 1
                base.with_suffix(".labels").write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError, "outside"):
                    draft.outcomes(row, np.array([[0, 1184]]), samples)

    def test_channel_independence_and_future_invariance(self):
        n = draft.NATIVE
        signal = np.zeros((n * 45 + 21, 2), np.int16)
        signal[n * 9 : n * 14, 0] = 1234
        with waveform(signal) as wav:
            x = draft.feed_wave(wav, frames)
        signal[: n * 20, 1] = 2222
        signal[n * 21 :, 0] = -3333
        with waveform(signal) as wav:
            y = draft.feed_wave(wav, frames)
        self.assertEqual(x["ids"].tolist(), [[0, 21 * 32]])
        self.assertEqual(y["ids"].tolist(), [[0, 21 * 32], [1, 27 * 32]])
        for key in ("ids", "timing", "frames"):
            np.testing.assert_array_equal(x[key][0], y[key][0])
        self.assertEqual(x["frames"].shape, (1, 120, 42))
        self.assertGreater(x["frames"][0, -1, 0], 0.03)
        self.assertEqual(x["frames"][0, 0, 0], 0.0)

    def test_filter_bounds_and_alias_suppression(self):
        samples = np.arange(draft.NATIVE * 76)

        def tone(hz):
            pcm = (30000 * np.sin(samples * 2 * np.pi * hz / draft.RATE)).astype("<i2").tobytes()
            chunk = 2 * draft.NATIVE
            history = [pcm[i : i + chunk] for i in range(0, len(pcm), chunk)]
            return draft.audio_window(history + [b"\xff" * chunk] * draft.QUIET)

        self.assertGreater(np.std(tone(1000)), 0.5)
        self.assertLess(np.std(tone(13500)), 0.01)
        self.assertEqual(tone(1000).shape, (38400,))

    def test_low_activity_and_subminimum_burst(self):
        a = np.zeros((draft.NATIVE * 64, 2), np.int16)
        a[: draft.NATIVE * 3, 1] = 1500
        a[5 * draft.NATIVE : 17 * draft.NATIVE, 0] = 280
        with waveform(a) as wav:
            x = draft.feed_wave(wav, frames)
        self.assertEqual(x["ids"].shape, (0, 2))
        self.assertEqual(x["timing"].shape, (0, 16))
        self.assertEqual(draft.pool(x["frames"], 4).shape, (0, 168))

    def test_no_partial_last_input_and_voice_held_until_release(self):
        listener = draft.Listener()
        with self.assertRaises(ValueError):
            listener.consume(b"\0")
        for amp in [330] * 4 + [260] * 5 + [220] * 6:
            self.assertIsNone(listener.consume(np.full(draft.NATIVE, amp, "<i2").tobytes()))
        cut, features, _ = listener.consume(bytes(2 * draft.NATIVE))
        self.assertEqual(cut, 16 * 32)
        self.assertAlmostEqual(features[0], np.log1p(9 * 32))

    def test_identical_reordered_blocks_and_order_independent_seed(self):
        x = np.arange(2 * 120 * 42, dtype=np.float32).reshape(2, 120, 42)
        ids = np.array([[0, 352], [1, 704]])
        y = draft.shuffle(x, ids, "test-clip")
        self.assertFalse(np.array_equal(x, y))
        np.testing.assert_array_equal(y, draft.shuffle(x[::-1], ids[::-1], "test-clip")[::-1])
        for before, after in zip(x, y, strict=True):
            self.assertEqual(
                sorted(b.tobytes() for b in before.reshape(-1, 4, 42)),
                sorted(b.tobytes() for b in after.reshape(-1, 4, 42)),
            )
        a, b = draft.pool(x, 4), draft.pool(y, 4)
        np.testing.assert_allclose(a[:, :84], b[:, :84], rtol=1e-6)
        self.assertFalse(np.allclose(a[:, 84:], b[:, 84:]))

    def test_roles_future_and_boundary(self):
        cut = 960 + 224
        for role in ("complete", "incomplete", "backchannel", "wait"):
            reason, data = draft.classify([mark(act=role)], 0, cut, cut + 640)
            self.assertEqual(reason, "scored")
            self.assertEqual(data["safe"], role == "complete")
        for lag in (0, 639, 640):
            reason, data = draft.classify([mark(), mark(cut + lag, cut + lag + 180)], 0, cut, 2500)
            self.assertEqual(reason, "scored")
            self.assertEqual(data["safe"], lag >= 640)
            self.assertEqual(data["return"], lag < 640)
        for cue in [mark(900, 1220, channel=1), mark(1330, 1610, speaker=1)]:
            self.assertTrue(draft.classify([mark(), cue], 0, cut, 2500)[1]["safe"])

    def test_ambiguity_and_censoring(self):
        cut = 1184
        for spans, reason in [
            ([mark(b=895)], "no_unique_anchor"),
            ([mark(), mark(770, 920)], "no_unique_anchor"),
            ([mark(act="unlabeled")], "unlabeled"),
            ([mark(), mark(1000, 1120)], "collision"),
            ([mark(), mark(111, 460)], "collision"),
            ([mark(), mark(1200, 1270, act="unlabeled")], "uncertain_future"),
        ]:
            self.assertEqual(draft.classify(spans, 0, cut, 2048), (reason, None))
        self.assertEqual(draft.classify([mark()], 0, cut, cut + 639), ("right_censored", None))
        self.assertTrue(draft.classify([mark(b=896)], 0, cut, 2048)[1]["safe"])

    def test_source_disjoint_no_hidden_access(self):
        found = set()
        for source in range(120):
            p = f"dir/s{source}_seg2_3_active.json"
            part = fold(p)
            found.add(part)
            self.assertEqual(part, fold(f"other/s{source}_seg4_active.json"))
            if part in ("evaluation", "reserve"):
                with self.assertRaisesRegex(ValueError, "Sealed"):
                    draft.extract({"clip": p}, "raw", None, 4)
                with self.assertRaisesRegex(ValueError, "Sealed"):
                    draft.outcomes({"clip": p}, None, None)
        self.assertEqual(found, {"train", "dev", "evaluation", "reserve"})

    def test_cache_requires_frozen_inputs(self):
        with tempfile.TemporaryDirectory() as path:
            target = Path(path) / "sample.npz"
            raw = draft.stamp({"audio": "a"}, "raw")
            draft.save(target, raw, ids=np.array([[0, 352]]))
            self.assertTrue(draft.cached(target, raw))
            self.assertFalse(draft.cached(target, draft.stamp({"audio": "b"}, "raw")))
            self.assertFalse(draft.cached(target, draft.stamp({"audio": "a"}, "unit232", raw)))
