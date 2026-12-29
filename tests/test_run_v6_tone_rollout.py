import copy
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts import run_v6_tone_rollout as launch

JOB = "7e" * 16


class TestCollection(unittest.TestCase):
    def test_token_exclusions(self):
        self.assertEqual(launch.excluded(self.vocab()), [2, 5, 6, 9])

    def vocab(self):
        return {
            "added_tokens_decoder": {
                "2": {"special": True, "content": "x"},
                "3": {"special": False, "content": "ok"},
                "5": {"special": True, "content": "eos"},
                "6": {"special": False, "content": "pad"},
                "9": {"special": False, "content": "aux"},
            },
            "additional_special_tokens": ["x"],
            "extra_special_tokens": {"slot": "aux"},
            "eos_token": "eos",
            "pad_token": "pad",
            "bos_token": None,
            "unk_token": None,
        }

    def test_no_unregistered_specials(self):
        for field, value in (
            ("extra_special_tokens", {"x": "unknown"}),
            ("additional_special_tokens", ["unknown"]),
            ("pad_token", "?"),
            ("added_tokens_decoder", {}),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                launch.excluded(self.vocab() | {field: value})

    def test_job_identity(self):
        self.assertEqual(launch.folder(JOB).name, JOB)
        for bad in [True, None, JOB + "/", "../" + JOB, "", JOB.upper(), "g" * 32]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                launch.folder(bad)

    def test_attest_paths(self):
        h = self.header()
        with TemporaryDirectory() as d:
            root = Path(d)
            for k in ("teacher.npz", "paths.npz"):
                (root / k).write_bytes(k.encode())
            r = self.record(root)
            launch.attest(r, h, JOB, "known", root)
            for name, value in (
                ("greedy_replay", False),
                ("unchanged", False),
                ("device", "Tesla P4"),
                ("study", "tone_readout"),
                ("job", "0" * 32),
                ("seconds", 7201),
                ("context_sha", "changed"),
                ("source", "wrong"),
                ("model_sha", "wrong"),
                ("peak_bytes", 32 * 1024**3),
                ("parameters", 42),
            ):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    launch.attest(r | {name: value}, h, JOB, "known", root)
            for name, value in (
                ("queries", 270),
                ("paths", 0),
                ("replayed", 268),
                ("altered", 4),
                ("generated_tokens", 10**9),
            ):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    launch.attest(
                        r | {"rollouts": r["rollouts"] | {name: value}}, h, JOB, "known", root
                    )
            for changes in (
                {"original": 1e-6},
                {"alternate_head": float("nan")},
                {"unplanned": 0},
                {"both": False},
            ):
                invalid = copy.deepcopy(r)
                invalid["teacher"]["projection_replay"].update(changes)
                with self.assertRaises(ValueError):
                    launch.attest(invalid, h, JOB, "known", root)
            modified = copy.deepcopy(r)
            modified["teacher"]["selected_gold_error"] = 0.00010001
            with self.assertRaises(ValueError):
                launch.attest(modified, h, JOB, "known", root)
            for outputs in (
                {"paths.npz": "wrong"},
                r["outputs"] | {"dev.npz": "unexpected"},
                r["outputs"] | {"../escape": "unexpected"},
            ):
                with self.assertRaises(ValueError):
                    launch.attest(r | {"outputs": outputs}, h, JOB, "known", root)
            (root / "paths.npz").write_bytes(b"x")
            with self.assertRaises(ValueError):
                launch.attest(r, h, JOB, "known", root)

    def header(self):
        return {
            "hardware": {"requested": "T4", "compute": "float16"},
            "files": {"inputs.json": "data"},
            "design": "plan",
        }

    def record(self, root):
        return {
            "hardware": self.header()["hardware"],
            "study": launch.STUDY,
            "device": "Tesla T4",
            "job": JOB,
            "source": "known",
            "plan": "plan",
            "inputs": "data",
            "parameters": 752393024,
            "model_sha": launch.CFG["anchor"]["model_sha"],
            "context_sha": launch.CFG["anchor"]["state"],
            "versions": {"transformers": "5.27.1", "torch": "2.14.1+cu130"},
            "load_seconds": 4,
            "peak_bytes": 234,
            "seconds": 5,
            "unchanged": True,
            "greedy_replay": True,
            "teacher": {
                "max_error": 0.0001,
                "selected_gold_error": 0.0,
                "projection_replay": {
                    "original": 0.0,
                    "alternate_head": 0.004,
                    "alternate_readout": 0.000001,
                    "both": 0.004,
                },
                "queries": 271,
                "tokens": 122203,
                "positions_checked": 34688,
                "opportunities": 303,
            },
            "fidelity": {"first_token_match": True, "incremental": 0.01, "suffix": 0.005},
            "rollouts": {
                "queries": 271,
                "paths": 1240,
                "opportunities": 156,
                "altered": 156,
                "replayed": 271,
                "generated_tokens": 7000,
                "at_cap": 5,
                "empty": 2,
            },
            "outputs": {k.name: launch.ps.digest(k) for k in root.iterdir()},
        }

    def test_settings_have_no_held_material(self):
        plan = json.loads(launch.BASE.read_bytes())
        receipt = json.loads(launch.INPUTS.read_bytes())
        settings, meta = launch.fields(plan, receipt, [248044, 248046])
        self.assertEqual(set(meta["files"]), {"train", "initial"})
        self.assertNotIn("local_tone", json.dumps([settings, meta]))
        self.assertNotIn("dev_tone", json.dumps([settings, meta]))
        self.assertNotIn("clusters", meta)
        self.assertEqual(settings["prompt"], 224)
        self.assertTrue(launch.PUBLIC.isdisjoint({"dev_tone.npz", "local_tone.npz", "sample.wav"}))
        for k, v in (("cap", 191), ("stops", [248044, 248046])):
            with self.subTest(k=k), self.assertRaises(ValueError):
                launch.fields(plan, receipt | {k: v}, [248044, 248046])
