import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts import v6_perceived_strength_features as p52
from scripts import v6_sina_listen as audio


class Dummy:
    def __init__(self):
        self.calls = []

    def stream(self):
        log = []
        self.calls.append(log)
        return SimpleNamespace(
            push=lambda chunk: log.append(chunk.copy()),
            scores=lambda: SimpleNamespace(
                numpy=lambda: np.full((3, 8), len(log), np.float32)
            ),
            vector=lambda: np.full(
                960, sum(np.count_nonzero(x) for x in log), np.float32
            ),
        )


def sample(n):
    return (0.6 * np.sin(np.arange(n) * 0.06)).astype("<f4")


def row(n):
    return audio.common.sha(sample(n)), n


class TerminalTests(unittest.TestCase):
    def test_final_only_reset_and_padding(self):
        model = Dummy()
        for n in (2561, 1280, 221):
            values = audio.encode(model, "wide", sample(n))
            self.assertEqual(len(model.calls[-1]), (n + 1279) // 1280)
            self.assertEqual(len(values), 2)
            self.assertEqual(values["wide"].shape, (5, 192))
            np.testing.assert_array_equal(values["wide"], n - 1)
            np.testing.assert_array_equal(values["wide_logits"], len(model.calls[-1]))
            wave = np.concatenate(model.calls[-1])
            np.testing.assert_array_equal(wave[:n], sample(n))
            self.assertFalse(wave[n:].any())
        self.assertEqual(len(model.calls), 3)

    def test_short_prosody_is_p52(self):
        from adaptive_s2s.causal_prosody import extract_causal_frames

        wave = sample(1280)
        frames, _, _ = extract_causal_frames(wave, None)
        np.testing.assert_array_equal(
            audio.prosody(wave.reshape(1, 1280)),
            p52.contour(frames.astype("<f2"), 1280)[0].astype("<f4"),
        )

    def test_long_prosody_uses_last_tick(self):
        ticks = sample(77 * 1280).reshape(77, 1280)
        result = audio.prosody(ticks)
        self.assertAlmostEqual(result[0], 77 * 0.08, places=5)
        self.assertTrue(np.isfinite(result).all())

    def test_bad_inputs(self):
        for bad in (
            np.array([], np.float32),
            sample(400).astype(float),
            sample(400)[None],
            np.array([np.inf], np.float32),
        ):
            with self.assertRaises(ValueError):
                audio.encode(Dummy(), "wide", bad)
        with self.assertRaises(ValueError):
            audio.encode(Dummy(), "target", sample(1280))

    def test_pinned_shapes_and_order(self):
        entries = [row(2400), row(2401)]
        values = audio.identity(entries)
        self.assertEqual(values["id"].shape, (2, 32))
        self.assertEqual(values["id"][0].tobytes().hex(), entries[0][0])
        np.testing.assert_array_equal(values["samples"], [2400, 2401])
        np.testing.assert_array_equal(values["ticks"], [2, 2])
        arr = audio.block("wide", Dummy(), entries, lambda uid, n: sample(n))
        with self.assertRaises(ValueError):
            audio.validate(arr, "wide", entries[::-1])
        changed = {**arr, "label": np.ones(2)}
        with self.assertRaises(ValueError):
            audio.validate(changed, "wide", entries)
        with self.assertRaises(ValueError):
            audio.block("wide", Dummy(), entries, lambda uid, n: sample(n) * 0.9)

    def test_finite_and_width(self):
        rows = [row(398)]
        arr = audio.block("wide", Dummy(), rows, lambda uid, n: sample(n))
        for replacement in (
            np.zeros((1, 4, 192), np.float32),
            arr["wide"].astype(float),
            arr["wide"] * np.nan,
        ):
            with self.assertRaises(ValueError):
                audio.validate({**arr, "wide": replacement}, "wide", rows)
        with self.assertRaises(ValueError):
            audio.validate({**arr, "ticks": arr["ticks"] + 1}, "wide", rows)

    def test_small_is_repeated(self):
        rows = [row(398)]
        arr = audio.block("wide", Dummy(), rows, lambda uid, n: sample(n))
        table = {key.replace("wide", "small"): value for key, value in arr.items()}
        table["prosody"] = np.ones((1, 20), np.float32)
        audio.validate(table, "small", rows)
        table["small"][0, 1] *= 2
        with self.assertRaises(ValueError):
            audio.validate(table, "small", rows)

    def test_blocks_bound_to_source_and_first_write(self):
        entries = [row(132), row(813)]
        data = audio.block("wide", Dummy(), entries, lambda uid, n: sample(n))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "block"
            meta = {"revision": 1}
            audio.write(path, meta, data)
            recovered = audio.read(path, meta, "wide", entries)
            for k in data:
                np.testing.assert_array_equal(recovered[k], data[k])
            with self.assertRaises(ValueError):
                audio.read(path, {"revision": 2}, "wide", entries)
            with self.assertRaises(ValueError):
                audio.write(path, meta, {**data, "wide": data["wide"] + 1})
            blob = path.read_bytes()
            path.write_bytes(blob[:-1] + bytes([blob[-1] ^ 1]))
            with self.assertRaises(ValueError):
                audio.read(path, meta, "wide", entries)

    def test_extremes_and_ties(self):
        self.assertEqual(
            audio.replay_indices([row(k) for k in [100, 21, 30, 345, 28]]), [4, 3, 1, 0]
        )
        self.assertEqual(audio.replay_indices([row(100)]), [0])
