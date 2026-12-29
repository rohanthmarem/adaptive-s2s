import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from adaptive_s2s.speaker_views import Projection
from scripts import v6_expressive_capture as capture
from scripts import v6_expressive_features as features
from scripts import v6_tone_listen as listen


def basis(width):
    n = width * 2
    return Projection(np.zeros(n), np.ones(n), np.zeros(n), np.eye(n, 2), np.ones(2))


class Head(nn.Module):
    def forward(self, x, previous):
        if previous.any():
            raise AssertionError("Leaked speaker history")
        return x[:, :8] + torch.arange(8, dtype=x.dtype), None


class Anchor(nn.Module):
    def __init__(self):
        super().__init__()
        self.cfg = SimpleNamespace(width=320)
        self.register_buffer("offset", torch.tensor(0.25))
        self.calls = 0

    def encode(self, frames, state=None):
        self.calls += 1
        values = frames[:, ::4, :1] * 0 + self.offset
        return values.expand(-1, -1, 320), None


class Dual(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = Anchor()

    def encode(self, frames):
        x, _ = self.anchor.encode(frames)
        return torch.cat([x, 2 * x], -1), None


class Stem(nn.Module):
    def features(self, x):
        return x.reshape(1, -1, 320).mean(-1, keepdim=True).expand(-1, -1, 512), None


class Context(nn.Module):
    layers = (8, 16, 24)

    def forward(self, x):
        frame = x[:, :, :1].expand(-1, -1, 1024)
        return frame, 2 * frame, torch.nn.functional.normalize(frame, dim=-1)


class Wave(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem, self.context = Stem(), Context()


def toy_readers():
    small = listen._Small(
        Anchor().eval(), {"small": basis(320)}, 0.0, tuple((Head().eval(), c) for c in (0.5, 1, 1.5))
    )
    widths = {"small": 320, "wide_delta": 320, "early": 1024, "middle": 1024, "final": 1024}
    head = SimpleNamespace(
        names=tuple(widths), bases={name: basis(width) for name, width in widths.items()},
        heads=tuple((Head().eval(), c) for c in (0.5, 1, 1.5)), power=0.0, layers=(8, 16, 24),
    )
    pair = SimpleNamespace(anchor=Dual().eval(), wave=Wave().eval(), widths=widths, reader=head)
    return {"small": listen.Reader("small", small), "pair": listen.Reader("pair", pair)}


def wave(n):
    return np.linspace(-0.5, 0.5, n, dtype=np.float32)


class FrozenViews(unittest.TestCase):
    def test_shared_padded_batch_matches_both_original_readers(self):
        pcm = wave(1500)
        readers = toy_readers()
        outputs = features.batch(readers, pcm)
        self.assertEqual(readers["small"].model.anchor.calls, 0)
        self.assertEqual(readers["pair"].model.anchor.anchor.calls, 1)
        for arm in ("small", "pair"):
            expected = listen.batch_reference(readers[arm], pcm)
            np.testing.assert_array_equal(outputs[arm].logits, expected[0])
        np.testing.assert_array_equal(outputs["small"].pooled[:320], np.full(320, 0.25))
        np.testing.assert_array_equal(outputs["small"].pooled[320:], np.zeros(320))
        signal = np.pad(pcm, (0, 1060)).reshape(-1, 320).mean(axis=1)
        directional = np.sign(signal) / 32
        np.testing.assert_allclose(outputs["pair"].pooled[:1024], directional.mean(), atol=1e-6)
        np.testing.assert_allclose(outputs["pair"].pooled[1024:], directional.std(), atol=1e-6)

    def test_streaming_covers_tail_and_has_no_previous_history(self):
        reader = toy_readers()["small"]
        for n in (1, 1280, 1700, 250):
            pcm = wave(n)
            observed = features.stream(reader, pcm)
            np.testing.assert_array_equal(observed.logits, listen.read(reader, pcm)[0])
            np.testing.assert_array_equal(observed.pooled[:320], np.full(320, 0.25))
            np.testing.assert_array_equal(observed.pooled[320:], np.zeros(320))

    def test_different_anchor_or_calibration_changes_identity(self):
        readers = toy_readers()
        previous = features.identity(readers)
        readers["pair"].model.reader.heads = tuple((head, 1.25) for head, _ in readers["pair"].model.reader.heads)
        self.assertNotEqual(previous, features.identity(readers))
        readers["pair"].model.anchor.anchor.offset.add_(1)
        with self.assertRaisesRegex(ValueError, "anchor"):
            features.identity(readers)

    def test_long_recordings_always_use_full_stream(self):
        clip = wave(128 * 1280 + 1)
        with patch.object(features, "batch", side_effect=AssertionError), patch.object(features, "stream") as reader:
            features.predict(toy_readers(), clip, True)
            self.assertEqual(reader.call_count, 2)
            self.assertTrue(all(call.args[1] is clip for call in reader.call_args_list))
        self.assertFalse(features.requires_stream(128 * 1280, True))
        self.assertTrue(features.requires_stream(1279, False))
        for n in (0, -1, 1500 * 1280 + 1):
            with self.assertRaises(ValueError):
                features.requires_stream(n, True)
        with self.assertRaises(ValueError):
            features.batch(toy_readers(), clip)

    def test_all_parity_limits_apply_per_arm_per_recording(self):
        output = features.batch(toy_readers(), wave(1555))["small"]
        reference = output.logits
        clean = features.errors(output, output, reference)
        self.assertTrue(features.accept(clean))
        for name, value in (("stream_max_abs_logit", 0.050001), ("stream_max_projection_mae", 0.001001),
                            ("stream_max_feature_mae", 0.001001), ("batch_max_abs_logit", 1.1e-5),
                            ("top_choice_identical", False)):
            self.assertFalse(features.accept(clean | {name: value}))
        self.assertFalse(features.accept(features.errors(output, output, reference[::-1])))
        with self.assertRaises(ValueError):
            features.errors(output, output, np.full(8, np.nan, dtype=np.float32))


def fixture():
    targets, records = {}, []
    for actor in ("ex01", "ex02", "ex03", "ex04"):
        for n in (1500, 1290, 1290, 2100, 128 * 1280 + 1):
            uid = f"{actor}_{len(records)}"
            targets[uid] = (actor, "unused", "unused")
            records.append({
                "uid_sha256": capture.audio.sha(uid.encode()),
                "pcm_sha256": capture.audio.sha(("pcm" + uid).encode()),
                "samples": n,
                "position": [len(records) % 3, 0, len(records)],
            })
    return {"records": records}, targets


class ParityAndSeal(unittest.TestCase):
    def test_predeclared_duration_extremes_and_digest_tie_break(self):
        manifest, targets = fixture()
        selected = capture.select(manifest, targets)
        rows = manifest["records"]
        self.assertEqual(len(selected), 8)
        for i in range(0, len(rows), 5):
            self.assertIn(min(r["pcm_sha256"] for r in rows[i + 1:i + 3]), selected)
            self.assertIn(rows[i + 3]["pcm_sha256"], selected)
            self.assertNotIn(rows[i + 4]["pcm_sha256"], selected)
        rows.reverse()
        self.assertEqual(capture.select(manifest, targets), selected)
        with self.assertRaises(ValueError):
            capture.select({"records": rows[:-5]}, targets)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest, self.targets = fixture()
        self.waves = {}
        for i, row in enumerate(self.manifest["records"]):
            signal = wave(row["samples"]) + np.float32(i / 100)
            key = capture.audio.pcm_digest(signal)
            row["pcm_sha256"] = key
            self.waves[key] = signal
        self.manifest["records"].sort(key=lambda row: row["position"])
        self.seal = "a" * 64
        self.enterContext(patch.object(capture, "COUNT", len(self.waves)))
        self.enterContext(patch.object(capture.audio, "load", return_value=(self.manifest, self.targets)))
        self.enterContext(patch.object(capture.audio, "iter_pcm", side_effect=self.replay))
        self.loader = self.enterContext(patch.object(features, "load", return_value=({}, "b" * 64)))
        self.output = {
            arm: SimpleNamespace(logits=np.arange(8, dtype=np.float32), pooled=np.ones(n, dtype=np.float32))
            for arm, n in (("small", 640), ("pair", 2048))
        }
        good = {
            "batch_max_abs_logit": 0.0, "stream_max_abs_logit": 0.0, "stream_max_projection_mae": 0.0,
            "stream_max_feature_mae": 0.0, "top_choice_identical": True,
        }
        self.parity = self.enterContext(patch.object(features, "compare", return_value={"small": good, "pair": good.copy()}))
        self.predict = self.enterContext(patch.object(features, "predict", return_value=self.output))

    def replay(self, fingerprint, root, *, shard):
        self.assertEqual((fingerprint, root), (self.seal, self.root))
        for row in self.manifest["records"]:
            if row["position"][0] == shard:
                key = row["pcm_sha256"]
                yield key, self.waves[key]

    def test_complete_capture_and_offline_verification_after_verified_resume(self):
        job = capture.Capture(self.seal, self.root)
        pin = job.parity()
        self.assertEqual(self.parity.call_count, 8)
        job.run(pin, 0, 1)
        calls = self.predict.call_count
        self.assertEqual(calls, 7)
        job.run(pin, 0, 1)
        self.assertEqual(self.predict.call_count, calls)
        with self.assertRaises((ValueError, FileNotFoundError)):
            job.finalize(pin)
        job.run(pin, 0, 12)
        self.assertEqual(self.predict.call_count, len(self.waves))
        self.assertTrue(all(call.args[2] for call in self.predict.call_args_list))
        self.loader.side_effect = AssertionError("No model for offline verification")
        index = job.finalize(pin)
        self.assertEqual(job.finalize(pin, index), index)
        with self.assertRaises(ValueError):
            job.finalize(pin, "d" * 64)
        with self.assertRaises((FileExistsError, ValueError)):
            job.finalize(pin)
        with job.path(1).open("ab") as stream:
            stream.write(b"unexpected")
        with self.assertRaises(ValueError):
            job.finalize(pin, index)

    def test_failed_parity_forces_streaming_on_every_recording(self):
        self.parity.return_value["pair"]["stream_max_abs_logit"] = 0.051
        job = capture.Capture(self.seal, self.root)
        pin = job.parity()
        job.run(pin, 1, 2)
        self.assertTrue(self.predict.called)
        self.assertFalse(any(call.args[2] for call in self.predict.call_args_list))

    def test_no_authorization_from_wrong_seal_or_model_or_changed_parity(self):
        job = capture.Capture(self.seal, self.root)
        pin = job.parity()
        with self.assertRaises(ValueError):
            job.run("0" * 64, 0, 1)
        altered = capture.Capture("1" * 64, self.root)
        with self.assertRaises(ValueError):
            altered.run(pin, 0, 1)
        self.loader.return_value = ({}, "c" * 64)
        with self.assertRaisesRegex(ValueError, "weight"):
            job.run(pin, 0, 1)
        self.predict.assert_not_called()

    def test_rejected_audio_or_nonfinite_features_never_publish_a_partial_shard(self):
        job = capture.Capture(self.seal, self.root)
        pin = job.parity()
        key = self.manifest["records"][0]["pcm_sha256"]
        with patch.dict(self.waves, {key: -self.waves[key]}), self.assertRaises(ValueError):
            job.run(pin, 0, 1)
        self.output["small"].pooled[0] = np.nan
        with self.assertRaises(ValueError):
            job.run(pin, 0, 1)
        self.assertFalse(job.path(0).exists())

    def test_invalid_range_and_bad_cached_block(self):
        job = capture.Capture(self.seal, self.root)
        pin = job.parity()
        for start, stop in ((-1, 1), (3, 3), (1, 13)):
            with self.assertRaises(ValueError):
                job.run(pin, start, stop)
        job.run(pin, 0, 1)
        path = job.path(0)
        with np.load(path, allow_pickle=False) as file:
            arrays = dict(file)
        arrays["pcm_sha256"] = arrays["pcm_sha256"][::-1]
        np.savez(path, **arrays)
        with self.assertRaises(ValueError):
            job.run(pin, 0, 1)
