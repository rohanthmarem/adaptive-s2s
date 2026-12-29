from __future__ import annotations

import io
import tempfile
import unittest
import wave
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from scripts import policy_ami_yeah_blocks as blocks
from scripts import policy_ami_yeah_inventory as inventory
from scripts.policy_ami_yeah import floor
from test_policy_ami_yeah_heads import item, token, xml


def window(index, ticks=2, part="fit", reason="eligible"):
    word = item(f"{index:032x}", index * 400_000, elapsed=ticks * 80_000 + 40_000, meeting=part)
    return inventory.Window(word, part, reason, word.point.stop - 4 * ticks, index, True)


def packet(shard, selected):
    collector = blocks.Collector(shard, selected)
    for group in shard.groups():
        collector.add(group, views(group))
    return collector.finish()


def views(group):
    rng = np.random.default_rng(132)
    values = {}
    for tag in blocks.VIEWS:
        x = rng.normal(size=(len(group.indices), 4 * max(group.lengths), 1024)).astype(np.float32)
        if tag in blocks.HIGH:
            x /= np.linalg.norm(x, axis=2, keepdims=True)
        for i, n in enumerate(group.lengths):
            x[i, 4 * n:] = 0
        values[tag] = x
    return values


def artificial_meetings(root):
    rows, facts, prior = [], {}, {}
    generator = np.random.default_rng(271)
    with ZipFile(root / "transcripts.zip", "x") as archive, (root / "legacy.jsonl").open("x") as fp:
        for i, part in enumerate(floor.PARTS):
            row = {"part": part, "split": "validation" if part == "evaluation" else "train",
                   "meeting": part, "team": part, "speakers": {"A": part + "a", "B": part + "b"},
                   "samples": 32_000, "ticks": 25}
            rows.append(row)
            word = floor.Word(part + "word", part + "a", "yeah", 1_000_000, 1_320_000)
            key = word.opaque
            archive.writestr(f"words/{part}.A.words.xml", xml([token(word.key, 1.0, 1.32, "Yeah")]))
            archive.writestr(f"words/{part}.B.words.xml", xml([token(part + "prior", 0.1, 0.6, "please")]))
            lines = [[key, part, part, word.speaker, 1_000_000, "admitted"],
                     [key, "offset", 1_320_000, 51, 66, False, None],
                     [key, "landmark", 1_160_000, 51, 58, False, None],
                     [key, "trim", 1_280_000, 51, 64, False, None]]
            facts[part] = {"membership_sha256": floor.sha("".join(map(floor.line, lines)))}
            prior[key] = (part, part, 54, 66, 3 * i)
            fp.write(floor.line(floor.window(row, word)))
            pcm = generator.integers(-2048, 2048, 32_000, dtype="<i2")
            with wave.open(str(root / f"{part}.Mix-Headset.wav"), "wb") as stream:
                stream.setparams((1, 2, 16_000, 0, "NONE", ""))
                stream.writeframes(pcm.tobytes())
            db = inventory.spectrum(inventory.waveform(pcm[54 * 320:66 * 320].tobytes()))
            native = np.zeros((100, 42), dtype="<f2")
            native[55:66, :32] = np.clip(db / 15 + 0.5, -4, 4)
            native[55:66, 38] = np.clip((db[:, 16:].mean(1) - db[:, :8].mean(1)) / 20, -4, 4)
            np.save(root / f"{part}.npy", native)
    return rows, facts, prior


class BlindSource(unittest.TestCase):
    def test_word_reader_rejects_reference_requests(self):
        for path in ("dialogueActs/test.A.dialog-act.xml", "words/../other.words.xml", "words/foo.xml"):
            with self.assertRaises(ValueError):
                inventory.Words(None).read(path)

    def test_original_exclusion_order_and_exact_legacy_interval(self):
        w = window(2)
        a = w.item
        native = ("fit", a.meeting, w.first, a.point.stop, w.tick)
        self.assertEqual(inventory.select(a, "fit", "header_ok", {a.team}, {a.key: native}), w)
        for status, reason in (("absent", "header_absent"), ("not_mono", "header_not_mono")):
            result = inventory.select(a, "fit", status, set(), {a.key: native})
            self.assertEqual(result.reason, reason)
            self.assertFalse(result.complete)
            self.assertEqual(inventory.select(a, "fit", status, set(), {}).reason, "no_complete_legacy_offset_window")
        failed = replace(a, point=replace(a.point, issue="self_conflict"))
        self.assertEqual(inventory.select(failed, "fit", "absent", set(), {}).reason, "original_offset_issue")
        for wrong in (("evaluation", *native[1:]), ("fit", "other", *native[2:]),
                      ("fit", a.meeting, w.first - 4, a.point.stop, 0)):
            with self.assertRaises(ValueError):
                inventory.select(a, "fit", "header_ok", set(), {a.key: wrong})
        with self.assertRaises(ValueError):
            inventory.select(replace(a, role="missing"), "fit", "absent", set(), {})

    def test_original_anchor_digest_rejects_wrong_or_repeated_keys(self):
        w = window(1)
        candidates = [w, replace(w, first=w.first + 4)]
        with self.assertRaises(ValueError):
            inventory.coverage(candidates)
        with self.assertRaises(ValueError):
            inventory.coverage([replace(w, item=replace(w.item, role="other"))])

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows, facts, prior = artificial_meetings(root)
            statuses = dict.fromkeys(floor.PARTS, "header_ok")
            with patch.multiple(floor, ARCHIVE=root / "transcripts.zip", INDEX=root / "legacy.jsonl",
                                frame_path=lambda key: root / f"{key}.npy"), patch.object(inventory, "AUDIO", root):
                panels = inventory.membership(rows, facts, prior, statuses, set(floor.PARTS))
                digests, evidence = inventory.scan(rows, panels, inventory.spectrum)
                self.assertEqual(evidence["aligned_frames"], 33)
                self.assertEqual(evidence["bytes"], 3 * 3 * 2560)
                self.assertEqual(set(digests), set(prior))
                self.assertEqual(len(inventory.fetch(rows, panels["evaluation"], digests)), 1)
                facts["evaluation"]["membership_sha256"] = "changed"
                with self.assertRaises(ValueError):
                    inventory.membership(rows, facts, prior, statuses, set(floor.PARTS))

    def test_reconstruct_header_gate_before_access_to_features(self):
        with patch.object(inventory.headers, "inventory", return_value={"changed": True}):
            with self.assertRaises(ValueError):
                inventory.statuses([], {"status_sha256": "original"})

    def test_signed_pcm_and_end_exclusive_reset_interval(self):
        w = window(1)
        x = np.arange(320 * (w.item.point.stop + 1), dtype="<i2")
        x[320 * w.first] = -32768
        fp = io.BytesIO()
        with wave.open(fp, "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes(x.tobytes())
        fp.seek(0)
        with wave.open(fp, "rb") as wav:
            raw = inventory.samples(wav, w)
            np.testing.assert_array_equal(inventory.waveform(raw), x[320 * w.first:320 * w.item.point.stop] / 32768.0)
            with self.assertRaises(ValueError):
                inventory.samples(wav, replace(w, reason="header_absent"))
            with self.assertRaises(ValueError):
                inventory.samples(wav, replace(w, item=replace(w.item, point=replace(w.item.point, stop=w.item.point.stop + 4))))

    def test_different_shift_per_frame_including_saturation(self):
        db = np.tile(np.arange(-80, 80, 5, dtype=float), (3, 1))
        target = np.zeros((3, 42))
        target[:, :32] = np.clip(db / 15 + np.array([-0.3, 2.5, 20])[:, None], -4, 4)
        target[:, 38] = np.clip((db[:, 16:].mean(1) - db[:, :8].mean(1)) / 20, -4, 4)
        self.assertEqual(inventory.alignment(db, target), 0)
        target[0, 15] += 0.005
        with self.assertRaises(ValueError):
            inventory.alignment(db, target)
        target[0, 15] -= 0.005
        target[2, 38] -= 0.003
        with self.assertRaises(ValueError):
            inventory.alignment(db, target)

    def test_causal_spectrum_excludes_the_unavailable_reset_frame(self):
        silence = inventory.spectrum(np.zeros(1280, dtype=np.float32))
        self.assertEqual(silence.shape, (3, 32))
        np.testing.assert_allclose(silence, -120.0, atol=0.0001)
        rng = np.random.default_rng(31)
        x = rng.normal(size=2560).astype(np.float32)
        baseline = inventory.spectrum(x)
        x[1280:] *= -1
        np.testing.assert_array_equal(inventory.spectrum(x)[:3], baseline[:3])
        self.assertEqual(inventory.MEL.shape, (513, 32))
        np.testing.assert_allclose(inventory.MEL.sum(0), 1, atol=1e-6)

    def test_tilt_and_mel_check_are_independent(self):
        db = np.zeros((1, 32))
        ref = np.zeros((1, 42))
        ref[0, 0] = -4
        with self.assertRaises(ValueError):
            inventory.alignment(db, ref)
        ref.fill(0)
        ref[0, 38] = 1
        with self.assertRaises(ValueError):
            inventory.alignment(db, ref)

    def test_missing_frame_and_nonfinite_rejected(self):
        for values in (np.zeros((1, 32)), np.full((2, 32), np.nan)):
            with self.assertRaises(ValueError):
                inventory.alignment(values, np.zeros((2, 42)))

    def test_manifest_contains_all_exclusions_and_only_eligible_digests(self):
        panels = {p: [] for p in floor.PARTS}
        a = window(1)
        b = window(2, reason="header_absent")
        panels["fit"] = [a, b]
        digests = {a.item.key: "a" * 64}
        for wrong in ({}, {**digests, b.item.key: "a" * 64}, {a.item.key: "not_a_hash"}):
            with self.assertRaises(ValueError):
                inventory.fingerprint(panels, wrong)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "test.jsonl"
            checksum = inventory.save_manifest(path, panels, digests)
            self.assertEqual(inventory.load_manifest(path, panels, checksum), digests)
            self.assertEqual(len(path.read_text().splitlines()), 2)
            with self.assertRaises(FileExistsError):
                inventory.save_manifest(path, panels, digests)
            panels["fit"].reverse()
            with self.assertRaises(ValueError):
                inventory.load_manifest(path, panels, checksum)
            with self.assertRaises(ValueError):
                inventory.load_manifest(path, panels, "wrong")


class Layout(unittest.TestCase):
    def test_never_cross_split_row_or_tick_bound(self):
        panels = {"fit": [window(i, 16) for i in range(34)],
                  "calibration": [window(1000 + i, 1, "calibration") for i in range(130)],
                  "evaluation": [window(2000, 3, "evaluation", "header_absent"), window(2001, 1, "evaluation")]}
        layout = list(blocks.layout(panels))
        self.assertEqual([s.number for s in layout], list(range(5)))
        self.assertEqual([s.ticks for s in layout], [512, 32, 128, 2, 1])
        self.assertEqual([s.part for s in layout], ["fit", "fit", "calibration", "calibration", "evaluation"])

    def test_frozen_oracle_groups_are_deterministic_and_include_long_and_padded_blocks(self):
        lengths = [16] * 8 + [1, 1, 2, 3, 4, 5, 6, 8] + [9] * 8
        panels = {p: [window(j * 50 + i, length, p) for i, length in enumerate(lengths)]
                  for j, p in enumerate(floor.PARTS)}
        layout = list(blocks.layout(panels))
        chosen = blocks.oracle(layout)
        self.assertEqual(len(chosen), 6)
        self.assertEqual(chosen, blocks.oracle(layout))
        for shard in layout:
            groups = [g for g in shard.groups() if g.key in chosen]
            self.assertEqual([max(g.lengths) for g in groups], [8, 16])

    def test_storage_limit_includes_oracle_and_staging(self):
        bound = blocks.projected(161248, 316, 768)
        self.assertLess(bound, blocks.PRIVATE_CAP)
        self.assertEqual(blocks.PRIVATE_CAP + blocks.RESERVE, 3 * 2**30)
        with self.assertRaises(ValueError):
            blocks.projected(161249, 316, 768)
        with self.assertRaises(ValueError):
            blocks.projected(161248, 316, 769)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "old.partial").write_bytes(b"evidence")
            with self.assertRaises(ValueError):
                blocks.ensure_space(root, blocks.PRIVATE_CAP)

    def test_foreign_partition_or_duplicate_window_fails(self):
        for entries in ([window(1, part="evaluation")], [window(1), window(1)]):
            with self.assertRaises(ValueError):
                list(blocks.layout({"fit": entries, "calibration": [], "evaluation": []}))


class FrameEvidence(unittest.TestCase):
    def setUp(self):
        self.shard = blocks.Shard(0, "fit", (window(1, 3), window(2, 1), window(3, 2)))
        self.group = next(self.shard.groups())
        self.chosen = {self.group.key}

    def test_stable_packing_matches_each_four_frame_mean_not_a_unit_mean(self):
        values = views(self.group)
        arrays, proof = packet(self.shard, self.chosen)
        self.assertEqual(self.group.indices, (1, 2, 0))
        expected = np.vstack([values["pair24"][i, :self.group.lengths[i] * 4] for i in (2, 0, 1)])
        means = expected.reshape(-1, 4, 1024).mean(axis=1)
        np.testing.assert_array_equal(arrays["pair"], means)
        self.assertLess(np.linalg.norm(arrays["pair"][0]), 1)
        blocks.validate("context", self.shard, self.chosen, arrays, proof)

    def test_nonoracle_arrays_reduce_immediately_while_preserving_hashes(self):
        reduced, proof = packet(self.shard, set())
        self.assertEqual(set(reduced), set(blocks.ARMS))
        full, original = packet(self.shard, self.chosen)
        self.assertEqual(proof, original)
        for arm in blocks.ARMS:
            np.testing.assert_array_equal(reduced[arm], full[arm])
        self.assertNotIn("low8", reduced)
        blocks.validate("context", self.shard, set(), reduced, proof)
        with self.assertRaises(ValueError):
            blocks.validate("context", self.shard, self.chosen, reduced, proof)

    def test_direction_norm_padding_nonfinite_length_and_missing_branches_fail(self):
        for tag, index in (("pair20", 0), ("pair24", 0), ("low8", 5), ("aligned20", 5), ("acted24", 0)):
            values = views(self.group)
            values[tag][0, index, 0] = np.nan if tag == "acted24" else 3
            with self.assertRaises(ValueError):
                blocks.Collector(self.shard, set()).add(self.group, values)
        values = views(self.group)
        del values["pair24"]
        with self.assertRaises(ValueError):
            blocks.Collector(self.shard, self.chosen).add(self.group, values)

    def test_incomplete_or_repeated_group_cannot_publish(self):
        collector = blocks.Collector(self.shard, self.chosen)
        with self.assertRaises(ValueError):
            collector.finish()
        collector.add(self.group, views(self.group))
        with self.assertRaises(ValueError):
            collector.add(self.group, views(self.group))

    def test_mutating_a_retained_direction_or_mean_breaks_replay(self):
        for field in ("pair", "low8", "aligned20", "acted24"):
            arrays, proof = packet(self.shard, self.chosen)
            name = next(key for key in arrays if key.endswith(field))
            arrays[name][0, 0] += 0.03
            with self.assertRaises(ValueError):
                blocks.validate("context", self.shard, self.chosen, arrays, proof)

    def test_committed_prefix_and_immutable_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            done, attempt = root / "done", root / "attempt"
            done.mkdir()
            attempt.mkdir()
            arrays, proof = packet(self.shard, self.chosen)
            digest = blocks.publish(done, attempt, "context", self.shard, "root", "root", self.chosen, arrays, proof)
            blocks.prefix(done, "context", [self.shard], "root", self.chosen, 1, digest)
            for changed in ("prior", "missing"):
                with self.assertRaises(ValueError):
                    blocks.prefix(done, "context", [self.shard], changed, self.chosen, 1, digest)
            with self.assertRaises(ValueError):
                blocks.prefix(done, "context", [self.shard], "root", self.chosen, 0, "root")
            with self.assertRaises(ValueError):
                blocks.publish(done, attempt, "context", self.shard, "root", digest, self.chosen, arrays, proof)
            with (done / self.shard.name / "arrays.npz").open("ab") as fp:
                fp.write(b"changed")
            with self.assertRaises(ValueError):
                blocks.prefix(done, "context", [self.shard], "root", self.chosen, 1, digest)
