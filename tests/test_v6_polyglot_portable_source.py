import io
import json
import unittest
import wave
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from adaptive_s2s import polyglot_mel as mel
from scripts import v6_polyglot_portable_source as audio
from scripts.v6_cache import digest, save


class TemporaryFiles(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(TemporaryDirectory()))
        self.stack.enter_context(patch.object(audio.original, "PACKS", self.root / "train"))


class TrainingTests(TemporaryFiles):
    def setUp(self):
        super().setUp()
        self.ticks = np.array([2, 1, 2], np.int64)
        self.proof = {
            "pins": {"frontend": "a" * 64},
            "split": "b" * 64,
            "rows": 3,
            "ticks": 5,
            "precision": "float16",
            "width": 80,
            "files": {},
        }
        self.parts = [np.full((8 * n, 80), i, np.float16) for i, n in enumerate(self.ticks)]
        for i, (start, end) in enumerate([(0, 2), (2, 3)]):
            path = audio.original.PACKS / f"mel_{i:03d}.npz"
            save(
                path,
                {"pins": self.proof["pins"], "range": [start, end], "split": self.proof["split"]},
                {"ticks": self.ticks[start:end], "mel": np.concatenate(self.parts[start:end])},
            )
            self.proof["files"][path.name] = digest(path)
        self.first = audio.original.PACKS / "mel_000.npz"

    def test_exact_shard_boundary_and_resumed_seek(self):
        self.assertTrue(audio.reuse_available(self.proof))
        bank = audio.TrainingMels(self.ticks, self.proof, 3)
        for i in (2, 0, 1, 2):
            np.testing.assert_array_equal(bank[i], self.parts[i])
        for i in (-1, 3):
            with self.assertRaises(ValueError):
                bank[i]

    def test_resealed_local_marker_cannot_replace_committed_digest(self):
        marker = self.first.with_suffix(".json")
        info = json.loads(marker.read_bytes())
        values = np.concatenate(self.parts[:2])
        values[0, 0] += 1
        save(self.first, info["inputs"], {"ticks": self.ticks[:2], "mel": values})
        with self.assertRaises(ValueError):
            audio.TrainingMels(self.ticks, self.proof, 3)[0]

    def test_range_and_tick_lineage(self):
        with self.assertRaises(ValueError):
            audio.TrainingMels(np.array([1, 2, 2], np.int64), self.proof, 3)[0]
        marker = self.first.with_suffix(".json")
        info = json.loads(marker.read_bytes())
        info["inputs"]["range"] = [1, 3]
        marker.write_text(json.dumps(info))
        with self.assertRaises(ValueError):
            audio.TrainingMels(self.ticks, self.proof, 3)[0]

    def test_partial_refused_absent_regenerated(self):
        self.first.unlink()
        with self.assertRaises(ValueError):
            audio.reuse_available(self.proof)
        with patch.object(audio.original, "PACKS", self.root / "missing"):
            self.assertFalse(audio.reuse_available(self.proof))


class SourceTests(TemporaryFiles):
    def test_only_requested_held_corpus_and_exact_order(self):
        counts = np.array([1, 1], np.int32)
        archive = self.root / "single.npz"
        np.savez(archive, ticks=counts)
        names = ["first", "last"]
        key = audio.italy.key(names)
        receipt = {
            "inputs": {"domain": "ravdess", "n": 2, "ticks": 2, "rows": key},
            "sha": digest(archive),
        }
        plan = {
            "ordering": {"groups": {"ravdess": [2]}},
            "feature": {"worker_frame_limit": 1024},
        }
        group = audio.Recordings(names, counts.astype(np.int64), None, {})
        self.stack.enter_context(patch.object(audio, "manifest", return_value={"ravdess": receipt}))
        source = self.stack.enter_context(patch.object(audio.listener, "file", return_value=archive))
        italian = self.stack.enter_context(patch.object(audio.italy, "archive"))
        self.stack.enter_context(patch.object(audio, "english", return_value=group))
        with audio.recordings("ravdess", plan, False) as result:
            self.assertEqual(result[0].names, names)
        source.assert_called_once_with("ravdess")
        italian.assert_not_called()
        group.names = names[::-1]
        with self.assertRaises(ValueError), audio.recordings("ravdess", plan, False):
            self.fail("Wrong order accepted")

    def test_english_training_alignment_and_pcm_before_crop(self):
        rows = []
        hashes = []
        for i, fold in enumerate([4, 0, -1, 4, 2]):
            path = self.root / f"{i}.wav"
            raw = np.full(1287, i + 1, "<i2")
            with wave.open(str(path), "wb") as out:
                out.setparams((1, 2, 16000, len(raw), "NONE", "raw"))
                out.writeframes(raw.tobytes())
            rows.append({
                "id": f"clip_{i}", "corpus": "cremad", "speaker": f"s{i}",
                "path": str(path), "fold": fold, "n_ticks": 1,
            })
            hashes.append(audio.array_hash(raw.astype(np.float32) / 32768))
        index = self.root / "index.npz"
        np.savez(index, ids=[json.dumps(r["path"]) for r in rows], hashes=hashes)
        meta = self.root / "rows.json"
        meta.write_text(json.dumps(rows))
        chunk = self.root / "chunk.json"
        chunk.write_text(json.dumps({"ids": ["clip_0", "clip_1", "clip_3", "clip_4"]}))
        manifests = {
            "polyglot_inputs.json": {"split": digest(meta)},
            "polyglot_plan.json": {"training": {"rows": 2, "ticks": 2, "mel_frames": 16}},
            "chunk_teacher_plan.json": {"data": {"manifest": str(chunk)}},
            "chunk_inputs.json": {"manifest": digest(chunk)},
        }
        plan = {"pcm": {"english_index_sha256": digest(index)}}
        self.stack.enter_context(patch.object(audio.source, "META", meta))
        self.stack.enter_context(patch.object(audio.source, "INDEX", index))
        self.stack.enter_context(patch.object(audio, "manifest", side_effect=manifests.__getitem__))
        self.stack.enter_context(
            patch.object(audio.source, "selection", return_value=(rows, *audio.source.select(rows)))
        )
        times = np.ones(4, np.int64)
        mask = np.array([False, True, False, True])
        group = audio.english(audio.DEV, times, mask, plan, False)
        self.assertEqual(group.ranks, {1: 0, 3: 1})
        self.assertEqual(group.read(3)[1], hashes[4])
        self.assertEqual(group.read(3)[0].shape, (1280,))
        held = audio.english("cremad", times[:1], None, plan, False)
        self.assertEqual(held.names, ["clip_2"])
        self.assertFalse(held.ranks)
        with self.assertRaises(ValueError):
            audio.english(audio.DEV, times, ~mask, plan, False)
        with Path(rows[4]["path"]).open("r+b") as out:
            out.seek(-2, 2)
            out.write(b"\x00\x00")
        with self.assertRaises(ValueError):
            group.read(3)

    def test_italian_development_does_not_read_test_or_labels(self):
        sizes = {"train": [2, 1], "dev": [1, 1]}
        for actor in ("b", "a"):
            with ZipFile(io.BytesIO(), "w") as z:
                prefix = "emozionalmente/metadata/split/"
                z.writestr(prefix + "train.csv", "file_name,actor\n3.wav,a\n1.wav,a\n")
                z.writestr(prefix + "dev.csv", f"file_name,actor\n2.wav,{actor}\n")
                files = ["1.wav", "2.wav", "3.wav", "4.wav"]
                train = np.array([True, False, True])
                if actor == "a":
                    with self.assertRaises(ValueError):
                        audio.publisher(z, files, train, sizes)
                else:
                    self.assertEqual(audio.publisher(z, files, train, sizes), files[:3])
                    with self.assertRaises(ValueError):
                        audio.publisher(z, files, ~train, sizes)

    def test_italian_pcm_retains_tail_offline_only(self):
        raw = np.ones(1281, "<i2")
        stream = io.BytesIO()
        with wave.open(stream, "wb") as f:
            f.setparams((1, 2, 16000, len(raw), "NONE", "raw"))
            f.writeframes(raw.tobytes())
        with ZipFile(io.BytesIO(), "w") as z:
            z.writestr(audio.italy.PREFIX + "1.wav", stream.getvalue())
            with patch.object(audio.italy, "order", return_value=["1.wav"]), patch.object(
                audio, "publisher", return_value=["1.wav"]
            ):
                group = audio.italian(z, np.array([2], np.int64), None)
                pcm, sha = group.read(0)
                self.assertEqual(len(pcm), 2 * mel.TICK)
                self.assertEqual(sha, audio.array_hash(pcm[:1281]))
                self.assertTrue(pcm[1280] > 0)
                self.assertFalse(pcm[1281:].any())

    def test_worker_frame_bound_and_length_types(self):
        for values in ([0], [1.0], [True], [257], [1, 2]):
            with self.assertRaises(ValueError):
                audio.lengths(np.asarray(values), 1, 1024)
        data = audio.lengths(np.array([1, 256], np.int32), 2, 1024)
        self.assertEqual(data.dtype, np.int64)
        np.testing.assert_array_equal(data, [1, 256])

    def test_development_reference_opens_only_ticks_and_train(self):
        path = self.root / "dev.npz"
        ticks = np.array([1, 2], np.int32)
        train = np.array([False, True])
        np.savez(path, ticks=ticks, train=train, y=np.array([object()], dtype=object))
        hashes = {"ticks": audio.array_hash(ticks), "train": audio.array_hash(train)}
        with patch.object(audio, "REFERENCE", path), patch.object(
            audio, "manifest", return_value={"inputs": {"arrays": hashes}}
        ):
            found, mask, order = audio.reference(audio.DEV, 2, 1024)
            np.testing.assert_array_equal(found, ticks)
            np.testing.assert_array_equal(mask, train)
            self.assertIsNone(order)
            np.savez(path, ticks=ticks, train=~train)
            with self.assertRaises(ValueError):
                audio.reference(audio.DEV, 2, 1024)
