import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import v6_grounded_step as step
from scripts import v6_grounded_step_run as run


def chain(root):
    identity = {"study": "mock", "key": step.digest(b"offline\n")}
    receipts = {k: root / (k + ".json") for k in run.NAMES}
    records, parents = {}, {}
    result = {"sha256": "fake", "arrays": "values", "fields": ["x"], "bytes": 4}
    for j, (stage, path) in enumerate(receipts.items()):
        value = dict(result)
        if stage in run.REPEAT:
            value.update({"verified": True, "repeated": run.REPEAT[stage]})
        row = {
            "stage": stage, "parents": dict(parents), "identity": identity,
            "cost": {"peak_rss_bytes": 100, "seconds": 1.0, "cumulative": float(j + 1)},
            "result": value, "promotion": False, "deployment": False,
        }
        path.write_bytes(step.canonical(row))
        records[stage] = row
        parents[stage] = run.digest(path)
    return identity, receipts, records


def json_read(path):
    return json.loads(path.read_bytes())


class StageTest(unittest.TestCase):
    def test_history_binds_every_receipt_and_total_cost(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            identity, receipts, records = chain(root)
            with (
                patch.object(run, "RECEIPT", receipts), patch.object(run, "committed", json_read),
                patch.object(run, "sha", run.digest),
            ):
                previous, parents, total = run.history("score", identity)
                self.assertEqual(list(previous), list(run.NAMES)[:-1])
                self.assertEqual(total, 7)
                self.assertEqual(parents["fit"], run.digest(receipts["fit"]))
                self.assertEqual(run.history("replay", identity)[2], 8)
                receipts["fit"].write_bytes(step.canonical(records["fit"] | {"note": "changed"}))
                with self.assertRaises(ValueError):
                    run.history("score", identity)
                receipts["fit"].unlink()
                with self.assertRaises(FileNotFoundError):
                    run.history("score", identity)

    def test_no_key_read_until_both_forecasts_and_committed_repeats(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            identity, receipts, records = chain(root)
            key = root / "sealed"
            with (
                patch.object(run, "KEY", key), patch.object(run, "RECEIPT", receipts),
                patch.object(run, "committed", json_read),
            ):
                for stage, upstream in run.REPEAT.items():
                    with patch.dict(records[stage]["result"], {"verified": False}), self.assertRaises(ValueError):
                        run.release(identity, records)
                    with patch.dict(records[upstream]["result"], {"arrays": "other"}), self.assertRaises(ValueError):
                        run.release(identity, records)
                    with patch.dict(records[stage], {"different": True}), self.assertRaises(ValueError):
                        run.release(identity, records)
                key.write_bytes(b"offline\n")
                self.assertEqual(run.release(identity, records), b"offline\n")
                key.write_bytes(b"other\n")
                with self.assertRaises(ValueError):
                    run.release(identity, records)

    def test_preflight_and_fit_never_request_public_examples_or_private_keys(self):
        for stage in ("preflight", "plan-memory", "encode", "fit"):
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder).resolve()
                receipts = {k: root / (k + ".json") for k in run.NAMES}
                artifacts = {k: root / (k + ".npz") for k in run.ARTIFACT}
                with (
                    patch.object(run, "RECEIPT", receipts), patch.object(run, "ARTIFACT", artifacts),
                    patch.object(run, "registration", return_value={"study": "test"}),
                    patch.object(run, "history", return_value=({}, {}, 0.0)),
                    patch.object(run.features, "assets"), patch.object(run, "peak", return_value=1024),
                    patch.object(run, "public", side_effect=AssertionError("Read public examples before inference")),
                    patch.object(run, "release", side_effect=AssertionError("Early key access")),
                    patch.object(run, "training", return_value={"test": True}),
                ):
                    result = run.execute(stage, run.time.perf_counter())
                    self.assertFalse(result["promotion"])

    def test_numeric_packet_roundtrip_exclusive_create_and_tampering(self):
        arrays = {"a": np.arange(5, dtype=np.float32), "b": np.zeros((2, 5), np.int16)}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder).resolve() / "mock.npz"
            info = run.save_packet(path, arrays)
            restored = run.read_packet(path, info)
            for name, value in arrays.items():
                np.testing.assert_array_equal(restored[name], value)
            self.assertEqual(info["bytes"], sum(v.nbytes for v in arrays.values()))
            with self.assertRaises(FileExistsError):
                run.save_packet(path, arrays)
            for bad in ({"fields": ["a"]}, {"bytes": 99}, {"arrays": "bad"}):
                with self.assertRaises(ValueError):
                    run.read_packet(path, info | bad)
            with path.open("ab") as f:
                f.write(b"tamper")
            with self.assertRaises(ValueError):
                run.read_packet(path, info)
            with self.assertRaises(ValueError):
                run.save_packet(path.with_name("bad.npz"), {"x": np.array([np.nan])})
            with self.assertRaises(ValueError):
                run.save_packet(path.with_name("bad.npz"), {"x": np.array([{}], object)})

    def test_cost_limits_apply_across_all_stages(self):
        with patch.object(run.time, "perf_counter", return_value=104.0):
            guard = run.Budget(100)
            with patch.object(run, "peak", return_value=run.features.BUDGET):
                self.assertEqual(guard()["cumulative"], 4.0)
                guard.prior = run.SECONDS - 4
                with self.assertRaises(TimeoutError):
                    guard()
            with patch.object(run, "peak", return_value=run.features.BUDGET + 1):
                with self.assertRaises(MemoryError):
                    guard()

    def test_stage_name_is_exclusive(self):
        with patch("sys.stderr"), patch.object(run, "execute") as launch:
            for argv in ([], ["--predict", "--score"], ["--score", "--replay"]):
                with self.assertRaises(SystemExit):
                    run.main(argv)
            launch.assert_not_called()
