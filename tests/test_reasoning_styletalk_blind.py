import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from scripts.reasoning_direct_store import digest, file_hash, read, save, sha
from scripts.reasoning_styletalk_blind import (
    compact, decode, encode_turn, packet, publish, read_packet, validate_expected, validate_output,
)
from scripts.reasoning_styletalk_fit import predict, query_order, text_hash
from scripts.reasoning_styletalk_model import AXES, BLOCKS, ROTATED, Choice, Listening
from scripts.reasoning_styletalk_release import Row
from scripts.v6_style_handoff import Audit, handout


def example():
    held, current, samples = {}, {}, {}
    for count in (1, 2, 3):
        group = f"group{count}"
        held[group] = []
        for index in range(count):
            name = f"{group}_{index}"
            path = name + ".wav"
            row = Row(group, "H " + group, "C " + group, "Reply " + name, path, name + "_reply.wav")
            held[group].append(row)
            data = np.full(1280 + index, count * 10 + index, dtype="<i2").tobytes()
            samples[sha(data)] = data
            current[path] = dict(frames=len(data) // 2, rate=16000, width=2, channels=1, sha256=sha(data))
    audit = Audit({k: k for k in held}, {k: [] for k in held}, {str(i): {"kept": 1} for i in range(1, 4)})
    transfer = handout(held, current, audit)
    roster, manifest = transfer.requests, transfer.by_key
    expected = dict(roster=digest(roster), manifest=digest(manifest), ticks=6, queries=6,
                    kept={"1": 1, "2": 1, "3": 1})
    return roster, manifest, expected, samples


def staged(path):
    rows, meta, expected, samples = example()
    (path / "current").mkdir(parents=True)
    save(path / "roster.json", rows)
    save(path / "manifest.json", meta)
    for key, item in meta.items():
        (path / "current" / (key + ".pcm")).write_bytes(samples[item["sha256"]])
    return expected


class BlindPacketTests(unittest.TestCase):
    def test_handoff_order_and_no_mapping(self):
        rows, meta, expected, _ = example()
        batch = packet(rows, meta, expected)
        self.assertEqual(batch, sorted(batch, key=query_order))
        self.assertEqual(sorted(len(x.options) for x in batch), [1, 2, 2, 3, 3, 3])
        self.assertTrue(all(tuple(sorted(x.options, key=text_hash)) == x.options for x in batch))
        self.assertEqual({x.key for x in batch}, set(meta))
        self.assertTrue(all(isinstance(x.words.history, str) for x in batch))

    def test_unexpected_fields_and_relabeling_rejected_even_if_rehashed(self):
        rows, meta, expected, _ = example()
        dyad = next(i for i, row in enumerate(rows) if len(row["options"]) == 2)
        changed = rows[dyad]
        for extra in ({"answer": 0}, {"curr_emotion": "sad"}, {"source": "leak"}, {"key": "../bad"},
                      {"history": ["bad"]}, {"current": "different"},
                      {"options": changed["options"][::-1]}, {"options": ["same", "same"]}):
            damaged = list(rows)
            damaged[dyad] = changed | extra
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                packet(damaged, meta, expected | {"roster": digest(damaged)})
        with self.assertRaises(ValueError):
            packet(rows[::-1], meta, expected | {"roster": digest(rows[::-1])})
        with self.assertRaises(ValueError):
            validate_expected(expected | {"ledger": []})

    def test_duplicate_pcm_or_partial_group_is_rejected(self):
        rows, meta, expected, _ = example()
        a, b = list(meta)[:2]
        swapped = meta | {b: meta[a]}
        with self.assertRaises(ValueError):
            packet(rows, swapped, expected | {"manifest": digest(swapped)})
        i = next(j for j, row in enumerate(rows) if len(row["options"]) == 3)
        removed = rows[:i] + rows[i+1:]
        reduced = {k: v for k, v in meta.items() if k != rows[i]["key"]}
        with self.assertRaises(ValueError):
            packet(removed, reduced, expected | dict(queries=5, ticks=5, roster=digest(removed),
                                                      manifest=digest(reduced), kept={"1": 1, "2": 2, "3": 0}))

    def test_file_boundary_hash_links_and_tails(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp).resolve() / "blind"
            expected = staged(path)
            batch, meta = read_packet(path, expected)
            self.assertEqual(sum(len(decode(path, x.key, meta[x.key])) for x in batch), 6 * 1280)
            key = batch[0].key
            current = path / "current" / (key + ".pcm")
            actual = current.read_bytes()
            current.write_bytes(bytes(len(actual)))
            with self.assertRaises(ValueError):
                decode(path, key, meta[key])
            current.write_bytes(actual)
            alias = path.parent / "duplicate"
            os.link(current, alias)
            with self.assertRaises(ValueError):
                decode(path, key, meta[key])
            alias.unlink()
            (path / "ledger.json").write_bytes(b"do not read")
            with self.assertRaises(ValueError):
                read_packet(path, expected)

    def test_pinned_opaque_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp).resolve() / "blind"
            expected = staged(path)
            with self.assertRaises(ValueError):
                read_packet(path, expected | {"manifest": "f" * 64})
            with self.assertRaises(ValueError):
                read_packet(path, expected | {"ticks": 5})
            actual = path / "manifest.json"
            shadow = actual.rename(path.parent / "shadow")
            actual.symlink_to(shadow)
            with self.assertRaises(ValueError):
                read_packet(path, expected)


class Front:
    @staticmethod
    def basis(waves):
        return dict(frames=np.arange(8 * 42, dtype=np.float32).reshape(8, 42), length=np.array([2]))

    @staticmethod
    def baselines(raw, waves):
        return {"pitch_level_clock": np.ones((1, 9)), "contour": np.ones((1, 16))}


class Encoder:
    @staticmethod
    def local_states(call, frames, lengths):
        return {"states": call(), "lengths": lengths // 4}


class UniformEstimator:
    prior = tuple(np.full(len(axis), 1 / len(axis)) for axis in AXES)

    def listen(self, words, signals):
        return Listening(self.prior, {name: self.prior for name in (*BLOCKS, ROTATED)})

    def candidate(self, words, text):
        return Choice(self.prior, 0.0, 0.0)


class BlindScoringTests(unittest.TestCase):
    def test_complete_ticks_and_pooling(self):
        wave = np.zeros(2560, dtype=np.float32)
        frames, control = compact(Front, wave)
        values = np.arange(6, dtype=np.float16).reshape(2, 3)
        pooled = encode_turn(Encoder, lambda: values, frames, 3)
        np.testing.assert_array_equal(pooled, [1.5, 2.5, 3.5, 1.5, 1.5, 1.5])
        np.testing.assert_array_equal(control["static32"], frames[:, :32].mean(0))
        self.assertEqual(control["causal42"].shape, (84,))
        self.assertEqual(control["timing"].tolist(), [2])
        with self.assertRaises(ValueError):
            compact(Front, wave[:-1])
        with self.assertRaises(ValueError):
            encode_turn(Encoder, lambda: values[:1], frames, 3)

    def test_all_controls_and_permutations_using_frozen_predict(self):
        rows, meta, expected, _ = example()
        batch = packet(rows, meta, expected)
        records = predict(UniformEstimator(), batch, {x.key: {} for x in batch})
        result = validate_output(batch, records)
        self.assertEqual(result["orders"], 2 * 2 + 3 * 6)
        self.assertEqual(len(result["arms"]), 116)
        triple = next(row for row in records if len(row["candidates"]) == 3)
        self.assertTrue(all(value is None for value in triple["picks"].values()))
        triple["picks"]["small_soft"] = triple["candidates"][1]
        with self.assertRaises(ValueError):
            validate_output(batch, records)

    def test_round_trip_and_repeated_write(self):
        rows, meta, expected, _ = example()
        requests = packet(rows, meta, expected)
        records = predict(UniformEstimator(), requests, {x.key: {} for x in requests})
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp).resolve() / "capture"
            result = publish(destination, records, validate_output(requests, records))
            self.assertEqual(result, read(destination / "summary.json"))
            self.assertEqual(result["predictions"], file_hash(destination / "predictions.jsonl"))
            self.assertEqual(result["ranked_queries"], 5)
            self.assertEqual(result["option_scores"], 13)
            with self.assertRaises(ValueError):
                publish(destination, records, result)

    def test_wrong_query_or_order_count_cannot_publish(self):
        rows, meta, expected, _ = example()
        batch = packet(rows, meta, expected)
        with self.assertRaises(ValueError):
            validate_output(batch, [])
        changed = [replace(batch[0], key="0" * 64), *batch[1:]]
        records = predict(UniformEstimator(), batch, {x.key: {} for x in batch})
        with self.assertRaises(ValueError):
            validate_output(changed, records)
        records[0]["orders"] += 1
        with self.assertRaises(ValueError):
            validate_output(batch, records)
    def test_rotations_probabilities_arms_and_option_digests_checked(self):
        rows, meta, expected, _ = example()
        batch = packet(rows, meta, expected)
        records = predict(UniformEstimator(), batch, {x.key: {} for x in batch})
        i = next(i for i, row in enumerate(records) if row["orders"] == 2)
        row = records[i]
        for change in ({"rotation": tuple(reversed(row["rotation"]))}, {"prior": [[0.0] * 5] * 3},
                       {"candidates": row["candidates"][::-1]}, {"picks": {}}, {"answer": 0}):
            damaged = list(records)
            damaged[i] = row | change
            with self.subTest(fields=list(change)), self.assertRaises(ValueError):
                validate_output(batch, damaged)
