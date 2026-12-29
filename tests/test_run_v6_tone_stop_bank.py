import copy
import hashlib
import json
import os
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import run_v6_tone_stop_bank as bank


JOB = "abcde123" * 4


def inputs():
    pins = json.loads(bank.TRANSPORT.read_bytes())
    files = {k: v for k, v in pins["files"].items() if k not in (bank.HERE.name, bank.BANK.name)}
    return {
        "study": "tone_rollout",
        "design": pins["local"][str(bank.roll.PLAN)],
        "hardware": {"requested": "T4", "compute": "float16"},
        "tokenizer": {"config.json": pins["config_sha"]},
        "checks": pins["parent_checks"],
        "files": files,
        "trainer": files["v6_tone_rollout_gpu.py"],
    }, pins


def audit():
    return {
        "tokens": 122203, "queries": 271, "paths": 1084, "cache_bytes": 1255467804,
        "stop_positions": 1084, "nonstop_positions": 121119, "positions_checked": 122203,
        "projection_groups": 68, "head_chunks": 955, "support_aligned": True,
        "passed": True, "unchanged": True, "max_error": 1e-5, "selected_gold_error": 1e-4,
        "seconds": 43.0, "all_seconds": 60.0, "min_length": 112, "max_length": 113,
    }


def record(header, digest):
    return {
        "job": JOB,
        "source": hashlib.sha256(bank._encode(header)).hexdigest(),
        "study": "tone_stop_bank",
        "hardware": {"requested": "T4", "compute": "float16"},
        "plan": header["design"],
        "transport": header["transport"],
        "inputs": header["files"]["inputs.json"],
        "model_sha": header["pins"]["model_sha"],
        "context_sha": header["files"]["context.pt"],
        "context_parameters": header["pins"]["context_parameters"],
        "parameters": 752393024,
        "device": "Tesla T4",
        "unchanged": True,
        "peak_bytes": 3 * 1024**3,
        "load_seconds": 30.0,
        "seconds": 100.0,
        "outputs": {"bank.npz": digest},
        "audit": audit(),
        "versions": {"torch": "2.14.1+cu130", "numpy": "2.2.0", "transformers": "5.27.1"},
    }


def stage_fixture(work):
    parent, pins = inputs()
    files = {bank.HERE.name: bank.HERE, bank.BANK.name: bank.BANK}
    for name in parent["files"]:
        local = work / "synthetic" / name
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(b"fixture")
        files[name] = local
        parent["files"][name] = pins["files"][name] = bank._digest(local)
    parent["trainer"] = parent["files"]["v6_tone_rollout_gpu.py"]
    return files, bank.extend(parent, pins, JOB)


class Tests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name).resolve()
        self.target = self.root / JOB
        self.enterContext(patch.object(bank, "WORK", self.root))

    def test_registered_static_sources_without_model_or_training_assets(self):
        parent, pins = inputs()
        with patch.object(bank.roll, "signature", return_value=({}, parent)):
            with patch.object(bank.ps, "committed", side_effect=bank._digest):
                _, header = bank.signature(self.root, JOB)
        self.assertEqual(header["transport"], bank._digest(bank.TRANSPORT))
        self.assertEqual(pins["parent_checks"], {p.name: bank._digest(p) for p in bank.roll.CHECKS})
        for name, digest in pins["files"].items():
            if name.endswith(".py"):
                path = Path("src" if "/" in name else "scripts") / name
                self.assertEqual(bank._digest(path), digest)
        self.assertNotIn("dev_tone.npz", header["files"])
        self.assertEqual(set(header["files"]) - parent["files"].keys(), {bank.HERE.name, bank.BANK.name})

    def test_job_and_training_only_parent(self):
        parent, pins = inputs()
        before = copy.deepcopy(parent)
        header = bank.extend(parent, pins, JOB)
        self.assertEqual(parent, before)
        self.assertNotEqual(header, bank.extend(parent, pins, "b" * 32))
        for job in ("", "a" * 31, "../foo", "G" * 32):
            with self.assertRaises(ValueError):
                bank.folder(job)
        for field in ("design", "trainer", "checks", "hardware", "tokenizer", "study"):
            with self.assertRaises(ValueError):
                bank.extend(parent | {field: "changed"}, pins, JOB)
        for extra in ("dev_tone.npz", "test_ids.json", "../hidden.py", "samples.wav"):
            changed = parent | {"files": parent["files"] | {extra: "a" * 64}}
            with self.assertRaises(ValueError):
                bank.extend(changed, pins, JOB)
        for key in ("train_tone.npz", "inputs.json", "initial_tone.npz", "context.pt", "settings.json"):
            changed = parent | {"files": parent["files"] | {key: "b" * 64}}
            with self.assertRaises(ValueError):
                bank.extend(changed, pins, JOB)

    def test_synthetic_stage_and_worker_binding_before_import(self):
        sample = stage_fixture(self.root)
        with patch.object(bank, "signature", return_value=sample):
            cmd = bank.request(self.root, self.target, JOB)
        stage = self.root / "stage"
        self.assertEqual(cmd[:6], ["colab-pool", "run", "--account", "auto", "--gpu", "T4"])
        self.assertIn("tonestopbank-" + JOB[:8], cmd)
        self.assertIn("--download-on-fail", cmd)
        self.assertEqual(bank._uploaded(stage, JOB, bank.STUDY, cmd[-1]), sample[1])
        for job, study, source in (
            ("f" * 32, bank.STUDY, cmd[-1]), (JOB, "tone_rollout", cmd[-1]), (JOB, bank.STUDY, "x")
        ):
            with self.assertRaises(ValueError):
                bank._uploaded(stage, job, study, source)
        (stage / "train_tone.npz").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            bank._uploaded(stage, JOB, bank.STUDY, cmd[-1])
        with self.assertRaises(FileExistsError):
            bank.request(self.root, self.target, JOB)

    def test_extra_nested_upload_or_command_drift_refused(self):
        original = bank.roll.remote.stage
        for label in ("upload", "command"):
            work = self.root / label
            fixture = stage_fixture(work)

            def altered(stage, *args):
                command = original(stage, *args)
                if label == "upload":
                    (stage / "inkling_duplex" / "held.txt").write_bytes(b"fixture")
                else:
                    command.remove("--download-on-fail")
                return command

            with patch.object(bank, "signature", return_value=fixture):
                with patch.object(bank.roll.remote, "stage", side_effect=altered):
                    with self.assertRaises(ValueError):
                        bank.request(work, work / JOB, JOB)

    def test_failed_worker_and_controller_keep_their_first_failure(self):
        with patch.dict(os.environ):
            with patch.object(bank, "_uploaded", side_effect=ValueError("sensitive")):
                with self.assertRaises(ValueError):
                    bank.worker(JOB, bank.STUDY, "bad", self.root, self.target)
        marker = self.target / "first_failure.json"
        original = marker.read_bytes()
        bank._failure(self.target, JOB, "later", RuntimeError())
        self.assertEqual(original, marker.read_bytes())
        self.assertNotIn(b"sensitive", original)
        self.assertEqual(json.loads(original)["phase"], "source")
        with patch.object(bank.uuid, "uuid4", return_value=SimpleNamespace(hex=JOB)):
            with patch.object(bank, "request", return_value=["not-executed"]):
                failure = subprocess.CalledProcessError(12, ["not-executed"])
                with patch.object(bank.subprocess, "run", side_effect=failure) as run:
                    with self.assertRaises(subprocess.CalledProcessError):
                        bank.launch(False)
                    self.assertEqual(run.call_count, 1)
                    self.assertEqual(run.call_args.kwargs["env"]["COLAB_CLI_ASSIGN_RETRIES"], "0")
        failed = self.root / ("stage_" + JOB) / "first_failure.json"
        self.assertEqual(json.loads(failed.read_bytes())["exit_code"], 12)

    def test_exact_teacher_accounting_and_fidelity(self):
        bank.validate(audit())
        for field in audit():
            for value in (None, -1, float("nan")):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    bank.validate(audit() | {field: value})
        for key in ("max_error", "selected_gold_error"):
            with self.assertRaises(ValueError):
                bank.validate(audit() | {key: 0.00010001})
        for extra in ({"passed": 1}, {"max_length": 192.0}, {"tokens": 122203.0}, {"dev": 0}):
            with self.assertRaises(ValueError):
                bank.validate(audit() | extra)

    def test_receipt_refuses_changed_anchors_hardware_sizes_and_extra_outputs(self):
        header = bank.extend(*inputs(), JOB)
        value = record(header, "a" * 64)

        def check(candidate):
            bank.attest(candidate, header, JOB, value["source"], "a" * 64)

        check(value)
        for k in set(value) - {"audit", "versions", "peak_bytes", "seconds", "load_seconds"}:
            with self.subTest(field=k), self.assertRaises(ValueError):
                check(value | {k: "changed"})
        for bad in (
            {"outputs": value["outputs"] | {"dev.npz": "b" * 64}},
            {"seconds": float("inf")}, {"load_seconds": 42}, {"peak_bytes": 16 * 1024**3},
            {"versions": value["versions"] | {"transformers": "5.27.0"}},
            {"versions": value["versions"] | {"torch": ""}}, {"unchanged": 1},
        ):
            with self.assertRaises(ValueError):
                check(value | bad)

    def test_portable_bank_round_trip_and_output_guard(self):
        import numpy as np

        self.enterContext(patch.dict(bank.SCHEMA, {"hidden": ("<f2", (bank.TOKENS, 2))}))
        values = {k: np.zeros(shape, dtype=dtype) for k, (dtype, shape) in bank.SCHEMA.items()}
        values["lengths"].fill(112)
        values["lengths"].flat[: bank.TOKENS - 112 * bank.PATHS] = 113
        values["stop_id"].fill(248046)
        self.target.mkdir()
        path = self.target / "bank.npz"
        bank.save(path, values, audit())
        with self.assertRaises(FileExistsError):
            bank.save(path, values, audit())
        header = bank.extend(*inputs(), JOB)
        receipt = record(header, bank._digest(path))
        (self.target / "source.json").write_bytes(bank._encode(header))
        (self.target / "complete.json").write_bytes(bank._encode(receipt))
        with patch.object(bank, "signature", return_value=({}, header)):
            self.assertEqual(bank.outputs(JOB), receipt)
            result = bank.load(JOB)
            for key, array in values.items():
                self.assertTrue(np.array_equal(array, result[key]))
            stage = self.root / ("stage_" + JOB)
            stage.mkdir()
            bank._failure(stage, JOB, "transfer", RuntimeError())
            with self.assertRaises(ValueError):
                bank.outputs(JOB)
            stage.rename(self.root / "retained-failure")
            (self.target / "source.json").write_bytes(bank._encode(header | {"job": "b" * 32}))
            with self.assertRaises(ValueError):
                bank.outputs(JOB)
            (self.target / "source.json").write_bytes(bank._encode(header))
            with zipfile.ZipFile(path, "a") as archive:
                archive.writestr("extra.npy", b"unregistered")
            with self.assertRaises(ValueError):
                bank.outputs(JOB)
            with self.assertRaises(ValueError):
                bank._archive(path, audit())
        for i, bad in enumerate((
            {"lengths": values["lengths"] - 1},
            {"d": np.zeros(bank.TOKENS, dtype=np.int32)},
            {"hidden": values["hidden"].T.copy()},
        )):
            wrong = self.root / f"wrong-{i}.npz"
            np.savez_compressed(wrong, **(values | bad))
            with self.assertRaises(ValueError):
                bank._archive(wrong, audit())
        for bad in (
            {"hidden": np.empty(1, dtype=object)}, {"stop_id": values["nonstop_id"]},
            {"nonstop_id": values["stop_id"]}, {"partial": values["d"]},
            {"nonstop_logit": values["d"] + np.float32(np.nan)},
        ):
            with self.assertRaises(ValueError):
                bank.save(self.root / "bad.npz", values | bad, audit())
