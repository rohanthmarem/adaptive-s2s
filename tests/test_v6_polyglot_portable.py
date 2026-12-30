import json
import unittest
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from adaptive_s2s import polyglot_mel as mel
from scripts import v6_polyglot_portable as bank
from scripts import v6_polyglot_portable_source as audio
from scripts.v6_cache import digest, save


class ProtocolTests(unittest.TestCase):
    def test_exact_non_crossing_geometry(self):
        plan, _ = bank.protocol()
        order = plan["ordering"]
        for split, n in zip(bank.SPLITS, (199, 24, 5, 21), strict=True):
            ranges = list(bank.layout(order, split))
            self.assertEqual(len(ranges), n)
            self.assertEqual(
                [i for _, _, lo, hi in ranges for i in range(lo, hi)],
                list(range(sum(order["groups"][split]))),
            )
        dev = list(bank.layout(order, bank.DEV))
        self.assertEqual(dev[111:113], [(0, 7104, 7104, 7106), (1, 0, 7106, 7170)])
        self.assertEqual(dev[-1], (1, 5504, 12610, 12674))

    def test_selection_checks_all_arms_and_first_tie(self):
        arms = list("abcdef")
        seeds = [1, 2, 3]
        powers = [0, 0.25]
        group = [{"seed": i, "file": "b" * 64, "score": 0.5} for i in seeds]
        good = {"selected": 0, "cases": [group, group]}
        models = dict.fromkeys(arms, good)
        bank.validate_fit({"models": models}, arms, seeds, powers)
        for corrupt in (
            {k: v for k, v in models.items() if k != "f"},
            models | {"a": good | {"selected": 1}},
            models | {"a": good | {"cases": [group]}},
            models | {"a": good | {"cases": [group, group[::-1]]}},
            models | {"a": good | {"cases": [group, group[:-1]]}},
            models | {"a": good | {"cases": [group, [r | {"file": ""} for r in group]]}},
            models | {"a": good | {"cases": [group, [r | {"score": np.nan} for r in group]]}},
        ):
            with self.assertRaises(ValueError):
                bank.validate_fit({"models": corrupt}, arms, seeds, powers)

    def test_no_held_read_before_development_and_fit_seals(self):
        with ExitStack() as stack:
            root = Path(stack.enter_context(TemporaryDirectory()))
            stack.enter_context(patch.object(bank, "PLAN", root / "plan.json"))
            stack.enter_context(patch.object(bank, "FIT", root / "fit.json"))
            stack.enter_context(patch.object(bank, "PRED", root / "pred.json"))
            stack.enter_context(patch.object(bank, "protocol", return_value=({}, {})))
            reader = stack.enter_context(patch.object(audio, "recordings"))
            for split in (*audio.DOMAINS, "emodb", "../other"):
                with self.assertRaises(ValueError):
                    bank.build(split, 1)
            bank.receipt(bank.DEV).write_text("{}")
            with self.assertRaises(ValueError):
                bank.verify("italian")
            reader.assert_not_called()


class BankTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(TemporaryDirectory()))
        self.model = mel.StreamMel(np.ones((80, 201), np.float32))
        self.plan = {
            "ordering": {"groups": {bank.DEV: [3, 1]}, "step": 2},
            "reuse": {"rows": 2},
            "feature": {"worker_frame_limit": 1024},
        }
        self.stamp = {"split": bank.DEV, "plan": "1" * 64}
        self.fronts = np.array([2, 2, 2, 65], np.int64)
        self.waves = [
            np.random.default_rng(i).uniform(-0.2, 0.2, n * mel.TICK).astype(np.float32)
            for i, n in enumerate(self.fronts)
        ]
        self.waves[1].fill(0)
        self.hashes = [audio.array_hash(w) for w in self.waves]
        self.reads = []
        self.cache = {
            rank: self.model(self.waves[i])[0].astype(np.float16)
            for rank, i in enumerate([0, 2])
        }
        self.stack.enter_context(patch.object(bank, "PLAN", self.root / "plan.json"))
        self.stack.enter_context(patch.object(bank, "ROOT", self.root / "portable"))
        self.stack.enter_context(patch.object(bank, "_BUILT", set()))
        self.stack.enter_context(patch.object(bank, "design", return_value=(self.plan, self.stamp)))
        self.stack.enter_context(patch.object(bank.original, "frontend", return_value=self.model))
        self.stack.enter_context(patch.object(audio, "reuse_available", return_value=True))
        self.stack.enter_context(patch.object(audio, "recordings", self.recordings))
        self.stack.enter_context(
            patch.object(bank, "committed", side_effect=lambda p: json.loads(p.read_bytes()))
        )
        self.folder = bank.ROOT / bank.DEV
        self.seal = bank.receipt(bank.DEV)

    @contextmanager
    def recordings(self, split, plan, reuse):
        self.assertEqual(split, bank.DEV)

        def read(i):
            self.reads.append(i)
            return self.waves[i], self.hashes[i]

        yield [
            audio.Recordings(
                ["A", "B", "C"], self.fronts[:3], read, {0: 0, 2: 1}, self.cache if reuse else None
            ),
            audio.Recordings(["D"], self.fronts[3:], lambda i: read(3 + i), {}),
        ]

    def replay(self):
        with patch.object(bank, "_BUILT", set()):
            return bank.verify(bank.DEV)

    def test_pause_resume_fresh_replay_and_sealed_segments(self):
        with patch.object(bank, "monotonic", side_effect=[0, 0, 1]):
            self.assertFalse(bank.build(bank.DEV, 1))
        self.assertEqual(self.reads, [0, 1])
        self.assertFalse(self.seal.exists())
        first = bank.packet(self.folder, 0)
        initial = digest(first)
        with self.assertRaises(ValueError):
            self.replay()
        self.assertTrue(bank.build(bank.DEV, 60))
        self.assertEqual(self.reads, [0, 1, 2, 3])
        self.assertEqual(digest(first), initial)
        with self.assertRaisesRegex(ValueError, "fresh process"):
            bank.verify(bank.DEV)
        self.cache.clear()
        self.assertTrue(self.replay())
        self.assertEqual(self.reads, list(range(4)) * 2)
        self.assertEqual(bank.frozen(bank.DEV)["reused"], 2)
        before = digest(self.seal)
        self.assertTrue(self.replay())
        self.assertEqual(digest(self.seal), before)
        packets = list(bank.segments(bank.DEV))
        self.assertEqual([(a, b) for a, b, _, _ in packets], [(0, 2), (2, 3), (3, 4)])
        for lo, hi, path, sha in packets:
            self.assertEqual(path.name, f"{lo:05d}.npz")
            self.assertEqual(sha, digest(path))
            with np.load(path, allow_pickle=False) as z:
                self.assertEqual(z.files, ["ticks", "mel"])
                counts = self.fronts[lo:hi]
                mel.unpack(z, counts)
                expected = mel.pack(self.model, self.waves[lo:hi], counts)
                self.assertEqual(z["mel"].tobytes(), expected["mel"].tobytes())
        with np.load(first, allow_pickle=False) as z:
            self.assertTrue(np.all(z["mel"][16:] == -1.5))

    def test_stale_last_block_blocks_first_yield(self):
        bank.build(bank.DEV, 60)
        self.replay()
        last = bank.packet(self.folder, 3)
        with last.open("ab") as file:
            file.write(b"foreign")
        with self.assertRaises(ValueError):
            next(bank.segments(bank.DEV))

    def test_timeout_and_interrupted_publication_never_publish_a_partial_seal(self):
        bank.build(bank.DEV, 60)
        with patch.object(bank, "_BUILT", set()), patch.object(
            bank, "monotonic", side_effect=[0, 0, 1]
        ):
            self.assertFalse(bank.verify(bank.DEV, 1))
        self.assertFalse(self.seal.exists())
        with patch.object(bank.os, "link", side_effect=OSError("interrupted")):
            with self.assertRaises(OSError):
                self.replay()
        self.assertFalse(self.seal.exists())
        self.assertTrue(self.replay())

    def test_raw_only_and_cached_paths_are_byte_identical(self):
        bank.build(bank.DEV, 60)
        paths = [bank.packet(self.folder, i) for i in (0, 2, 3)]
        other = self.root / "rebuilt"
        with patch.object(bank, "ROOT", other), patch.object(
            audio, "reuse_available", return_value=False
        ):
            self.assertTrue(bank.build(bank.DEV, 60))
            for i, path in zip((0, 2, 3), paths, strict=True):
                self.assertEqual(digest(path), digest(bank.packet(other / bank.DEV, i)))

    def test_first_pass_does_not_recompute_training_fft(self):
        with patch.object(bank.source, "stream_pack", wraps=bank.source.stream_pack) as pack:
            bank.build(bank.DEV, 60)
            self.assertEqual(pack.call_count, 1)
        self.cache.clear()
        with patch.object(mel, "pack", wraps=mel.pack) as pack:
            self.replay()
            self.assertEqual(pack.call_count, 4)

    def test_swapped_equal_duration_reuse_detected_by_replay(self):
        self.cache[0], self.cache[1] = self.cache[1], self.cache[0]
        self.assertTrue(bank.build(bank.DEV, 60))
        with self.assertRaises(ValueError):
            self.replay()
        self.assertFalse(self.seal.exists())

    def test_changed_full_pcm_digest_detected_even_with_same_mel(self):
        bank.build(bank.DEV, 60)
        self.hashes[2] = "f" * 64
        with self.assertRaises(ValueError):
            self.replay()
        self.assertFalse(self.seal.exists())

    def test_unknown_member_rejected_after_local_marker_update(self):
        bank.build(bank.DEV, 60)
        first = bank.packet(self.folder, 0)
        meta = json.loads(first.with_suffix(".json").read_bytes())["inputs"]
        with np.load(first, allow_pickle=False) as z:
            arrays = dict(z)
        save(first, meta, arrays | {"other": np.ones(2)})
        with self.assertRaises(ValueError):
            bank.build(bank.DEV, 60)
        with self.assertRaises(ValueError):
            self.replay()
        self.assertFalse(self.seal.exists())

    def test_untouched_gaps_links_and_interrupted_write(self):
        self.folder.mkdir(parents=True)
        bank.packet(self.folder, 2).parent.mkdir()
        with self.assertRaises(ValueError):
            bank.build(bank.DEV, 60)
        bank.packet(self.folder, 2).parent.rmdir()
        target = bank.packet(self.folder, 0).parent
        target.symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(ValueError):
            bank.build(bank.DEV, 60)
        target.unlink()
        with patch.object(bank, "save", side_effect=OSError("interrupted")):
            with self.assertRaises(OSError):
                bank.build(bank.DEV, 60)
        self.assertFalse(list(self.folder.iterdir()))
        self.assertFalse(self.seal.exists())
