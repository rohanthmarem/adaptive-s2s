import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from scripts import decode_d46 as run
from scripts import decode_d46_stage as stage
from scripts.reasoning_audio_repair import slim_weights as slim
from scripts.reasoning_audio_repair.common import encoded, sha


class SnapshotTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "synthetic.safetensors"
        header = encoded({
            "z": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]},
            "model.visual.v": {"dtype": "F16", "shape": [1], "data_offsets": [4, 6]},
            "a.A_log": {"dtype": "BF16", "shape": [1], "data_offsets": [6, 8]},
        })
        self.raw = struct.pack("<Q", len(header)) + header + struct.pack("<HHHH", 0x3F80, 0xC000, 0, 0x3F00)
        self.path.write_bytes(self.raw)
        self.digest = sha(self.raw)
        self.expected = [
            slim.Weight("z", (2,), "BF16", "F16", 4, sha(struct.pack("<ee", 1, -2))),
            slim.Weight("a.A_log", (1,), "BF16", "F32", 4, sha(struct.pack("<f", 0.5))),
        ]
        self.root = slim.identity(self.expected)
        self.table = [w.digest for w in self.expected]
        with self.path.open("rb") as stream:
            self.inventory = stage.header.read_header(stream.fileno())

    def snapshot(self, table=None):
        arm = "reference" if table is None else "sealed"
        return stage.Snapshot({self.path.name: self.digest}, self.root, arm, table, {})

    def read(self, snapshot, path=None):
        with (path or self.path).open("rb") as stream:
            return snapshot.reference(stream.fileno(), self.inventory, self.digest)

    def test_real_cpu_reference_and_restored_identities_match(self):
        control = self.snapshot()
        self.assertEqual(control.fingerprint(self.path), self.digest)
        self.assertEqual(self.read(control), self.expected)
        sealed = self.snapshot(control.report["digests"])
        sealed.fingerprint(self.path)
        with patch.object(stage, "cpu_reference", side_effect=AssertionError):
            self.assertEqual(self.read(sealed), self.expected)
        self.assertEqual(sealed.report["digest_table_sha256"], sha(encoded(self.table)))
        self.assertEqual(sealed.report["checkpoint_bytes"], len(self.raw))
        self.assertEqual(control.report["cpu_reference_payload_bytes"], 8)
        self.assertEqual(sealed.report["cpu_reference_payload_bytes"], 0)

    def test_missing_repeated_or_substituted_descriptor_stops(self):
        snapshot = self.snapshot(self.table)
        with self.assertRaises(ValueError):
            self.read(snapshot)
        snapshot.fingerprint(self.path)
        other = self.path.with_name("other")
        other.write_bytes(self.raw)
        with self.assertRaises(ValueError):
            self.read(snapshot, other)
        self.read(snapshot)
        with self.assertRaises(ValueError):
            self.read(snapshot)

    def test_omitted_bytes_still_authenticated(self):
        self.path.write_bytes(self.raw[:-3] + b"1" + self.raw[-2:])
        with self.assertRaisesRegex(ValueError, "snapshot_changed"):
            self.snapshot(self.table).fingerprint(self.path)

    def test_changed_header_authority(self):
        snapshot = self.snapshot(self.table)
        snapshot.fingerprint(self.path)
        self.inventory["header_sha256"] = "1" * 64
        with self.assertRaisesRegex(ValueError, "inventory_changed"):
            self.read(snapshot)

    def test_wrong_length_order_or_hash_stops(self):
        for table in ([], self.table[:1], self.table * 2, self.table[::-1], ["0" * 64] * 2, ["x"] * 2):
            snapshot = self.snapshot(table)
            snapshot.fingerprint(self.path)
            with self.subTest(table=table), self.assertRaises(ValueError):
                self.read(snapshot)

    def test_sealed_digests_do_not_override_readback(self):
        snapshot = self.snapshot(self.table)
        snapshot.fingerprint(self.path)
        weights = self.read(snapshot)
        with self.assertRaisesRegex(ValueError, "cast_mismatch"):
            slim.materialize({w.name: w for w in weights}, weights, lambda name: name == "z",
                             lambda value, weight: value, lambda value, weight: "0" * 64)

    def test_binding_is_scoped_to_decode(self):
        from scripts import v6_prosem

        plan = self.path.with_name("plan.json")
        plan.write_bytes(encoded({"reference_pin": self.root}))
        spec = {"decoder": {"weights": {self.path.name: self.digest}}}

        def fake(job, report):
            v6_prosem.digest(self.path)
            with self.path.open("rb") as stream:
                result = slim.reference(stream.fileno(), self.inventory, self.digest)
            report["loader"] = {"comparison": {"reference_pin": slim.identity(result)}}
            return "synthetic"

        with (
            patch.object(stage, "decode_complete", fake),
            patch.object(slim, "PLAN", spec),
            patch.object(run.serial.prior, "PLAN", plan),
        ):
            job = {"mode": "complete", "arm": "sealed", "digests": self.table}
            self.assertEqual(stage.decode(job, {}), "synthetic")
            with self.assertRaises(ValueError):
                stage.decode(job | {"digests": []}, {})
        self.assertIs(slim.reference, stage.cpu_reference)
        self.assertIs(v6_prosem.digest, stage.digest)


def sample(index, previous, published=80):
    table = [sha(b"fixture")] * 335
    reference = run.ORDER[index] == "reference"
    comparison = dict.fromkeys(run.CHECKS, "pinned") | {
        "tensors": 335, "bytes": 1_545_692_352, "reference_ns": 12, "load_and_compare_ns": 8,
    }
    decoder = {
        "context": "context", "language_setup_ns": 26, "process_cpu_ns": 22,
        "loader": {
            "limit_restored": True, "cache_limit_bytes": run.serial.prior.CACHE_BYTES, "comparison": comparison,
        },
        "digests": table, "digest_table_bytes": len(encoded(table)), "digest_table_sha256": sha(encoded(table)),
        "checkpoint_bytes": 1_746_942_600, "checkpoint_hash_ns": 3,
        "cpu_reference_payload_bytes": 1_746_882_752 if reference else 0,
        "cpu_reference_postcast_bytes": comparison["bytes"] if reference else 0,
    }
    listen = {"runtime": "pinned", "cue": {"tick_source": "stream"}, "recognized_ns": 30}
    row = {
        "study": "D46", "plan_sha256": "plan", "index": index, "arm": run.ORDER[index], "previous_sha256": previous,
        "mode": "complete", "replay": False, "external_guard_required": True, "status": "matched",
        "started_ns": 10, "admitted_ns": 20, "published_after_recognition_ns": published,
        "stages": {"listen": listen, "decode": decoder}, "after_recognition_ns": {"first_nonzero_pcm": 47},
        "signature": dict.fromkeys(run.serial.REQUEST + run.serial.AUDIO, 1) | {
            "limited": False, "incomplete": False, "status": "candidate", "rate": 24000,
            "asr_sha256": "a" * 64, "text_sha256": "b" * 64, "sentence_sha256": ["c" * 64], "eligible": False,
        },
    }
    return row | {"elapsed_ns": run.clocks(row)}


class ScheduleTest(unittest.TestCase):
    def test_registration_and_public_input(self):
        plan, anchor, expected = run.protocol()
        self.assertEqual(len(plan), 64)
        self.assertEqual(anchor, sha(run.serial.PLAN.read_bytes()))
        self.assertEqual(expected["input_pcm_sha256"], run.serial.prior.SMOKE)

    def test_digest_linked_order_and_no_fifth_run(self):
        with (
            TemporaryDirectory() as folder,
            patch.object(run, "OUTPUT", Path(folder).resolve() / "d46"),
            patch.object(run.serial, "OUTPUT", Path(folder).resolve() / "d45"),
        ):
            def write(root, row):
                name = root / str(row["index"]) / "model.json"
                name.parent.mkdir(parents=True)
                raw = encoded(row)
                name.write_bytes(raw)
                return name, sha(raw)

            origin = sample(0, None) | {"study": "D45", "plan_sha256": "anchor"}
            name, digest = write(run.serial.OUTPUT, origin)
            baseline = {k: origin["signature"][k] for k in run.serial.REQUEST + run.serial.AUDIO}
            args = SimpleNamespace(mode="complete", d45=name, reference_sha256=digest, after=[])
            for index in range(4):
                _, _, previous, table, rows = run.history(args, "plan", "anchor", baseline)
                self.assertEqual(len(rows), index)
                self.assertEqual(table is None, index == 0)
                row = sample(index, previous) | {"d45_sha256": digest}
                args.after.append(write(run.OUTPUT, row))
            with self.assertRaisesRegex(ValueError, "schedule_complete"):
                run.history(args, "plan", "anchor", baseline)
            args.after = args.after[1:2]
            with self.assertRaises(ValueError):
                run.history(args, "plan", "anchor", baseline)
            with self.assertRaisesRegex(ValueError, "receipt_digest"):
                run.receipt(name, "0" * 64, run.serial.OUTPUT)

    def test_pair_orders_include_publication_and_negative_results(self):
        for left, right in ((sample(0, None), sample(1, None, 75)), (sample(2, None, 75), sample(3, None))):
            pair = run.comparison(left, right, 12)
            self.assertEqual(pair["reference_minus_sealed_ns"]["published_from_recognition"], 5)
            self.assertEqual(pair["reference_minus_sealed_ns"]["internal_nonzero_from_recognition"], 0)
            self.assertEqual(pair["uses_if_prep_charged_separately"], 3)
        slower = run.comparison(sample(0, None), sample(1, None, 88), 12)
        self.assertIsNone(slower["uses_if_prep_charged_separately"])

    def test_decoder_cutoff_reaps_child(self):
        with patch.object(run.subprocess, "Popen") as spawn:
            child = spawn.return_value.__enter__.return_value
            child.communicate.side_effect = SystemExit(143)
            with self.assertRaises(SystemExit):
                run.decoder({}, {}, 3)
            child.kill.assert_called_once()
            child.wait.assert_called_once()

    def test_corrupt_table_aborts_before_synthesis(self):
        row = sample(1, None)
        original = sample(0, None)["stages"]

        def fake_pipeline(args, expected, info, dispatch):
            dispatch("decode", {"transcript": "synthetic"})
            dispatch("synthesize", {})

        def wrong_table(inputs, decode, lock):
            decode.update(sample(1, None)["stages"]["decode"])
            decode["digests"][0] = sha(b"changed")

        with (
            patch.object(run.serial, "pipeline", fake_pipeline),
            patch.object(run, "decoder", wrong_table),
            patch.object(run.serial, "stage") as synthesize,
        ):
            with self.assertRaisesRegex(ValueError, "table_changed"):
                run.execute(None, row, {}, original, original["decode"]["digests"], 3)
            synthesize.assert_not_called()
