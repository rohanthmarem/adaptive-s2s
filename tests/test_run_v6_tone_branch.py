import copy
import tempfile
import unittest
from pathlib import Path

from scripts import run_v6_tone_branch as runner


class TestBranchTransport(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.tag = "b" * 32
        self.header = {
            "states": {
                "context": "b" * 64,
                "branch": "c" * 64,
                "rotated": "d" * 64,
                "base": runner.CFG["anchor"]["model_sha"],
            },
            "design": "1" * 64,
            "files": {"inputs.json": "e" * 64},
            "hardware": runner.hardware.profile("T4"),
        }
        for name in ("teacher.npz", "paths.npz"):
            (self.base / name).write_bytes(name.encode())
        self.record = {
            "source": "a" * 64,
            "job": self.tag,
            "study": runner.STUDY,
            "plan": self.header["design"],
            "inputs": "e" * 64,
            "versions": {"transformers": "5.27.1"},
            "hardware": runner.hardware.profile("T4"),
            "device": "Tesla T4",
            "seconds": 600,
            "generation_seconds": 535.0,
            "peak_bytes": 4000000000,
            "load_seconds": 3.0,
            "parameters": 752393024,
            "teacher": {
                "queries": 73,
                "tokens": 32112,
                "opportunities": 400,
                "positions_checked": 9120,
                "selected_gold_error": 1e-6,
                "max_error": 1e-6,
            },
            "unchanged": True,
            "queries": 73,
            "paths": 876,
            "duplicate_anchor": True,
            "states": copy.deepcopy(self.header["states"]),
            "context_sha": runner.CFG["anchor"]["state"],
            "model_sha": runner.CFG["anchor"]["model_sha"],
            "fidelity": {"first_token_match": True, "incremental": 0.001, "suffix": 0.001},
            "outputs": {p.name: runner.ps.digest(p) for p in self.base.iterdir()},
        }

    def audit(self, record):
        runner.attest(record, self.header, self.tag, "a" * 64, self.base)

    def test_authentic(self):
        self.audit(self.record)

    def test_refuse_changes(self):
        for key, value in (
            ("paths", 877),
            ("queries", 72),
            ("duplicate_anchor", False),
            ("states.branch", "d" * 64),
            ("device", "L4"),
            ("teacher.selected_gold_error", 1.01e-4),
            ("teacher.queries", 74),
            ("teacher.tokens", 32111),
            ("teacher.positions_checked", 9345),
            ("teacher.max_error", float("nan")),
            ("source", ""),
            ("generation_seconds", -1),
            ("teacher.opportunities", 1169),
            ("plan", ""),
            ("model_sha", ""),
            ("parameters", 0),
            ("hardware", {}),
            ("outputs.paths.npz", "0" * 64),
        ):
            with self.subTest(key=key):
                r = copy.deepcopy(self.record)
                obj, field = key.split(".", 1) if "." in key else ("", key)
                (r[obj] if obj else r)[field] = value
                with self.assertRaises(ValueError):
                    self.audit(r)

    def test_symlink_refused(self):
        src = self.base / "teacher.npz"
        renamed = src.rename(self.base / "copy")
        src.symlink_to(renamed)
        with self.assertRaises(ValueError):
            self.audit(self.record)

    def test_expected_inputs_only(self):
        self.assertEqual(set(runner.CFG["public_artifacts"]), runner.PUBLIC)
        self.assertNotIn("train_tone.npz", runner.PUBLIC)
        self.assertNotIn("order_tone.npz", runner.PUBLIC)
        for k in ("abc", "b" * 31, "0" * 33, "../" + "b" * 32, "B" * 32):
            with self.assertRaises(ValueError):
                runner.folder(k)
        self.assertEqual(runner.folder(self.tag).name, self.tag)

    def test_controller_receipt(self):
        a = {
            "study": "tone_branch_fit",
            "collection": runner.CFG["training_job"],
            "development_accessed": False,
            "promote": False,
            "implementation": {"deterministic": True, "threads": 1, "device": "cpu"},
            "training": {
                "parameters": 16416,
                "initial": "1" * 64,
                "arms": {
                    k: {
                        "start": "1" * 64,
                        "state": h,
                        "accepted": 48,
                        "steps": 48,
                        "blocked": 0,
                        "max_nll_excess": 0,
                    }
                    for k, h in (("branch", "2" * 64), ("rotated", "3" * 64))
                },
            },
            "checkpoints": {
                k: {"state": h, "sha256": h, "bytes": 100}
                for k, h in (("branch", "2" * 64), ("rotated", "3" * 64), ("initial", "1" * 64))
            },
        }
        self.assertEqual(runner.controllers(a), {"branch": "2" * 64, "rotated": "3" * 64})
        for group, key, value in (
            ("", "development_accessed", True),
            ("implementation", "threads", 8),
            ("training", "parameters", 16415),
            ("training.arms.branch", "state", "1" * 64),
            ("training.arms.rotated", "start", "2" * 64),
            ("training.arms.rotated", "accepted", -1),
        ):
            b = copy.deepcopy(a)
            ref = b
            if group:
                for part in group.split("."):
                    ref = ref[part]
            ref[key] = value
            with self.assertRaises(ValueError):
                runner.controllers(b)
