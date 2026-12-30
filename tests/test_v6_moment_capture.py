import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from adaptive_s2s.moment_ticks import project, validate_basis
from adaptive_s2s.speaker_views import Projection
from scripts import v6_moment_capture as capture


def projection():
    return Projection(
        np.ones(2048),
        np.full(2048, 2.0),
        np.full(2048, 0.5),
        np.eye(2048, 192),
        np.r_[np.full(64, 4.0), np.ones(128)],
    )


class Toy:
    def __call__(self, x, n):
        valid = torch.arange(x.size(1))[None] < n[:, None]
        h = torch.cat([x, x], -1)
        return tuple((h + i).masked_fill(~valid[:, :, None], 10000.0) for i in range(4))

    def step(self, tick, state):
        return self(tick, torch.tensor([4])), state


class TickProjection(unittest.TestCase):
    def test_four_frames_projected_after_averaging_and_before_rounding(self):
        basis = projection()
        x = np.zeros((8, 1024), np.float32)
        x[0, 0] = 24
        x[4:, 1] = -100
        x[:, 64:] = np.inf
        with self.assertRaises(ValueError):
            project(x, basis)
        x[:, 64:] = 100
        got = project(x, basis)
        expected = np.full((2, 64), -0.5, np.float64)
        expected[0, 0] = 1
        expected[1, 1] = -3.25
        np.testing.assert_array_equal(got, expected)
        self.assertEqual(got.dtype, np.float64)

    def test_incomplete_and_empty_frames(self):
        for n, d in [(0, 1024), (10, 1024), (4, 512)]:
            with self.subTest(n=n, d=d), self.assertRaises(ValueError):
                project(np.zeros((n, d), np.float32), projection())

    def test_ineligible_basis(self):
        base = projection()
        for candidate in [
            base._replace(variance=np.ones(64)),
            base._replace(axes=base.axes.T),
            base._replace(std=np.zeros(2048)),
            base._replace(variance=np.full(192, np.nan)),
            base._replace(mean=base.mean.astype(np.float32)),
        ]:
            with self.assertRaises(ValueError):
                validate_basis(candidate)


class Capture(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.model = Toy()
        self.ticks = np.array([5, 2, 1, 8, 6, 1, 9, 3])
        self.frames = (
            np.random.default_rng(54)
            .normal(size=(self.ticks.sum() * 4, 512))
            .astype(np.float16)
        )
        self.bases = dict.fromkeys([8, 12, 16], projection())
        self.prior = capture.pool.encode(self.model, self.frames, self.ticks, "wf")

    def emit(self, replay=False):
        return capture.block_values(
            self.model, self.frames, self.ticks, self.bases, self.prior, replay
        )

    def test_time_and_input_order_across_size_buckets_and_last_short_row(self):
        packed, errors = self.emit(True)
        self.assertEqual(errors, {"hidden": 0.0, "projected": 0.0})
        means = (
            self.frames[:, :64]
            .astype(np.float32)
            .reshape(-1, 4, 64)
            .mean(1)
            .astype(np.float64)
        )
        expected = np.concatenate([(means + i - 2) / 4 for i in (1, 2, 3)], 1)
        self.assertEqual(packed.dtype, np.float16)
        np.testing.assert_allclose(
            packed, expected.astype(np.float16), rtol=0, atol=0.0005
        )
        again, checks = self.emit()
        self.assertIsNone(checks)
        np.testing.assert_array_equal(packed, again)

    def test_nonterminal_stream_mismatch(self):
        step = self.model.step

        def wrong(tick, state):
            values, _ = step(tick, state)
            if state == 2:
                values[1][0, 0, 0] += 1
            return values, (state or 0) + 1

        self.model.step = wrong
        with self.assertRaisesRegex(ValueError, "stream"):
            self.emit(True)

    def test_one_prior_sample_changed_in_each_layer(self):
        for x in self.prior.values():
            old = x[0, 0]
            x[0, 0] = np.nextafter(old, np.float32(np.inf))
            with self.assertRaisesRegex(ValueError, "pooled"):
                self.emit()
            x[0, 0] = old

    def test_longer_than_a_stem_chunk_is_a_single_recording(self):
        self.ticks = np.array([97])
        self.frames = np.zeros((388, 512), np.float16)
        self.prior = capture.pool.encode(self.model, self.frames, self.ticks, "wf")
        data, errors = self.emit(True)
        self.assertEqual(data.shape, (97, 192))
        self.assertEqual(errors["hidden"], 0)

    def test_missing_tap(self):
        del self.bases[8]
        with self.assertRaises(ValueError):
            self.emit()


class Files(unittest.TestCase):
    def test_no_gaps_or_partial_or_stray_components(self):
        names = ["00000.npz", "00064.npz", "00128.npz"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for bad in ("00128.npz", "00000.tmp", "00000.json", "xxxx.npz"):
                (root / bad).touch()
                with self.assertRaises(ValueError):
                    capture.prefix(root, names)
                (root / bad).unlink()
            for name in ["00000.npz", "00000.json"]:
                (root / name).touch()
            self.assertEqual(capture.prefix(root, names), 1)
            with self.assertRaises(ValueError):
                capture.prefix(root, ["00000.npz"] * 2)

    def test_turn_boundary_and_finite_layout(self):
        ticks = np.array([2, 1])
        x = np.ones((3, 192), np.float16)
        capture.validate(x, ticks)
        for bad in [x.T, x[1:], x.astype(np.float32), np.full_like(x, np.nan)]:
            with self.assertRaises(ValueError):
                capture.validate(bad, ticks)
        for bad in [np.array([0, 3]), np.array([1.5, 1.5])]:
            with self.assertRaises(ValueError):
                capture.validate(x, bad)

    def test_no_held_partition_without_frozen_fit(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(capture, "FIT", Path(tmp) / "missing.json"),
        ):
            with self.assertRaises(ValueError):
                capture.require("cremad", False)
            with self.assertRaises(ValueError):
                capture.require("unknown", False)

    def test_committed_metadata_binds_the_compressed_ticks(self):
        ticks = np.array([3, 1])
        a = np.ones((4, 192), np.float16)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "00000.npz"
            meta = {"ticks": ticks.tolist(), "key": "group"}
            capture.save(path, meta, {"ticks": a})
            sha = capture.digest(path)
            np.testing.assert_array_equal(capture.checked(path, meta, sha), a)
            with self.assertRaises(ValueError):
                capture.checked(path, meta | {"ticks": [2, 2]}, sha)
            capture.save(path, meta, {"ticks": a + 1})
            with self.assertRaises(ValueError):
                capture.checked(path, meta, sha)
