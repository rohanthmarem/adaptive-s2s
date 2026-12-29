import copy
import io
import tempfile
import unittest
import zipfile
from pathlib import Path

from scripts import run_v6_tone_cpu as job


def fake(p):
    return {
        "sources": {"code": "123"},
        "collection": "abc",
        "worker": {"paths": 271},
        "worker_sha256": "xyz",
        "implementation": {"device": "cpu", "threads": 1, "deterministic": True},
        "training": {
            "arms": {
                a: {"steps": 48, "accepted": 48, "blocked": 0, "max_nll_excess": 0, "state": a}
                for a in ("branch", "rotated")
            }
        },
        "checkpoints": {
            a: {"sha256": job.sha(p / (a + ".pt")), "bytes": 1, "state": a} for a in job.NAMES
        },
        "study": "tone_branch_fit",
        "development_accessed": False,
        "promote": False,
        "archive": "key",
        "independent_replay": True,
    }


class TestCPU(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for n in job.NAMES:
            (self.root / (n + ".pt")).write_bytes(b"x")
        self.record = fake(self.root)
        self.expected = {
            k: self.record[k] for k in ("sources", "collection", "worker", "worker_sha256")
        }

    def audit(self, data):
        job.attest(data, self.expected, "key", self.root)

    def test_pass(self):
        self.audit(self.record)

    def test_refusal(self):
        for key in (
            "collection",
            "archive",
            "sources",
            "worker",
            "worker_sha256",
            "study",
            "development_accessed",
            "promote",
            "independent_replay",
        ):
            value = self.record[key]
            with self.subTest(field=key), self.assertRaises(ValueError):
                self.audit(self.record | {key: not value})

    def test_cpu(self):
        for k, v in (("device", "cuda"), ("threads", 2), ("deterministic", False)):
            with self.subTest(field=k), self.assertRaises(ValueError):
                self.audit(self.record | {"implementation": self.record["implementation"] | {k: v}})

    def test_budget(self):
        for k, v in (
            ("steps", 47),
            ("accepted", 47),
            ("state", "wrong"),
            ("max_nll_excess", 0.000001),
        ):
            sample = copy.deepcopy(self.record)
            sample["training"]["arms"]["branch"][k] = v
            with self.subTest(field=k), self.assertRaises(ValueError):
                self.audit(sample)

    def test_changed_checkpoint_same_length(self):
        (self.root / "rotated.pt").write_bytes(b"y")
        with self.assertRaises(ValueError):
            self.audit(self.record)

    def test_unauthorized_additions(self):
        for name in (
            "local_tone.npz",
            "dev_tone.npz",
            "reference.json",
            "../train_tone.npz",
            "scripts/other.py",
            "context.pt",
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                job.allowed(job.ALLOWED | {name})
        with self.assertRaises(ValueError):
            job.allowed(job.ALLOWED - {"paths.npz"})
        job.allowed(job.ALLOWED)

    def test_duplicate_or_escaping(self):
        for name in ("../here", "/root", "x/../y"):
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as z:
                z.writestr(name, b"x")
            buf.seek(0)
            with self.subTest(name=name), self.assertRaises(ValueError), zipfile.ZipFile(buf) as z:
                job.extract(z, self.root)

    def test_command(self):
        out = job.command(self.root, "a" * 32, "a" * 64)
        self.assertEqual(out[:4], ["colab-pool", "run", "--account", "auto"])
        self.assertNotIn("--gpu", out)
        self.assertEqual(out.count("--upload"), 1)
        self.assertEqual(out.count("--download"), 1)
        self.assertIn("--download-on-fail", out)
