import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from adaptive_s2s.polyglot_mel import StreamMel, pack, unpack


class StreamingTest(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(296109)
        self.filters = g.uniform(0, 0.025, (80, 201)).astype(np.float32)
        self.x = g.normal(0, 0.027, (1280 * 13,)).astype(np.float32)
        self.model = StreamMel(self.filters)

    def test_independent_explicit_window_reference(self):
        actual, state = self.model(self.x)
        self.assertEqual(actual.shape, (104, 80))
        self.assertEqual(actual.dtype, np.float32)
        self.assertEqual(state.ticks, 13)
        self.assertEqual(state.past.shape, (240,))
        src = np.pad(self.x.astype(np.float64), (240, 0))
        peak = -10
        values = []
        for i in range(13):
            block = []
            for j in range(i * 8, 8 * (i + 1)):
                f = np.fft.rfft(src[j * 160 : j * 160 + 400] * np.hanning(401)[:-1])
                mel = self.filters.astype(np.float64) @ (f.real**2 + f.imag**2)
                block.append(np.log10(np.maximum(1e-10, mel)))
            peak = max(peak, np.max(block))
            values.extend((np.maximum(block, peak - 8) + 4) / 4)
        assert_allclose(actual, values, atol=1e-6, rtol=0)

    def test_each_split_and_pcm_ownership(self):
        self.x[:5120] *= 1e-5
        whole, end = self.model(self.x)
        for split in range(1, 13):
            p = self.x[: 1280 * split].copy()
            front, cache = self.model(p)
            p[:] = 0
            old = cache.past.copy()
            back, new = self.model(self.x[1280 * split :], cache)
            assert_array_equal(cache.past, old)
            assert_array_equal(np.concatenate((front, back)), whole)
            assert_array_equal(new.past, end.past)
            self.assertEqual(new.peak, end.peak)
            self.assertEqual(new.ticks, end.ticks)

    def test_no_global_reference_or_peek(self):
        w = np.zeros(1280 * 3, np.float32)
        y, _ = self.model(w)
        assert_array_equal(y, -1.5)
        w[1280] = 1
        after, _ = self.model(w)
        assert_array_equal(y[:8], after[:8])
        self.assertGreater(after[8:].max(), y.max())
        self.assertTrue((after[-8:] > y[-8:]).all())
        assert_array_equal(self.model(np.zeros_like(w))[0], y)

    def test_last_sample_present(self):
        w = np.zeros(1280, np.float32)
        w[-1] = 1
        zero, _ = self.model(w * 0)
        end, _ = self.model(w)
        assert_array_equal(end[:7], zero[:7])
        self.assertGreater(np.max(end[7] - zero[7]), 0)

    def test_constructor_and_input_contract(self):
        for bad in [
            np.ones((80, 200), np.float32),
            self.filters.astype("f8"),
            -self.filters,
            self.filters * np.nan,
            np.zeros_like(self.filters),
        ]:
            with self.subTest(), self.assertRaises(ValueError):
                StreamMel(bad)
        for bad in [
            self.x[None],
            self.x[:-1],
            self.x.astype("f8"),
            self.x[:0],
            self.x * np.inf,
            self.x * np.nan,
            np.full_like(self.x, 1.2),
        ]:
            with self.subTest(), self.assertRaises(ValueError):
                self.model(bad)
        self.filters.fill(0)
        self.assertGreater(self.model(self.x)[0].std(), 0)

    def test_state_boundaries(self):
        _, cache = self.model(self.x)
        for bad in [
            replace(cache, peak=np.nan),
            replace(cache, peak=-20),
            replace(cache, ticks=True),
            replace(cache, ticks=363),
            replace(cache, past=np.zeros(239, np.float32)),
            replace(cache, past=cache.past.astype(np.float64)),
            replace(cache, past=cache.past * np.inf),
        ]:
            with self.subTest(), self.assertRaises(ValueError):
                self.model(self.x, bad)
        self.assertEqual(self.model(self.x, replace(cache, ticks=362))[1].ticks, 375)

    def test_packing_resets_each_example_and_preserves_order(self):
        waves = [self.x, self.x[:1280] * 0, self.x[1280:3840]]
        ticks = np.array([13, 1, 2], np.int64)
        data = pack(self.model, waves, ticks)
        self.assertEqual(set(data), {"mel", "ticks"})
        self.assertEqual(data["mel"].dtype, np.float16)
        self.assertEqual(data["mel"].shape, (128, 80))
        with TemporaryDirectory() as root:
            path = Path(root) / "test.npz"
            np.savez(path, **data)
            with np.load(path, allow_pickle=False) as saved:
                parts = unpack(saved, ticks)
                for x, actual in zip(waves, parts, strict=True):
                    assert_array_equal(actual, self.model(x)[0].astype(np.float16))
        for wrong in [ticks[::-1], ticks[:-1], ticks.astype(np.int32), np.array([13, 0, 2])]:
            with self.subTest(), self.assertRaises(ValueError):
                pack(self.model, waves, wrong)
        for corrupt in [
            data | {"extra": True},
            data | {"mel": data["mel"].astype(np.float32)},
            data | {"mel": data["mel"][:-1]},
            data | {"mel": data["mel"] * np.nan},
            data | {"ticks": ticks[::-1]},
            data | {"ticks": ticks.astype(np.int32)},
        ]:
            with self.subTest(), self.assertRaises(ValueError):
                unpack(corrupt, ticks)
