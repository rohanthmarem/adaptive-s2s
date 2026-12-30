import copy
import json
import tempfile
import unittest
from pathlib import Path

from scripts import run_v6_grounded as job


class Registered(unittest.TestCase):
    def setUp(self):
        self.design = json.loads(job.PLAN.read_bytes())
        self.sha = {k: "a" * 64 for k in job.FILES}
        self.sha.update(self.design["development"]["baselines"]["files"])

    def header(self, tokens=None):
        return job.header(
            self.design,
            self.sha,
            job.SEALED,
            "d" * 64,
            [10533, 27083] if tokens is None else tokens,
        )

    def test_learning_runtime_has_no_labels_for_dev(self):
        data = {k for k in self.sha if not k.endswith(".py")}
        self.assertEqual(
            data,
            {
                "train.npz",
                "original.npz",
                "no_cue.npz",
                "no_rule.npz",
                "swapped.npz",
                "first.pt",
                "ce.pt",
                "dpo.pt",
            },
        )
        for name in ("data", "inputs", "score", "plan"):
            self.assertFalse(any(f"grounded_{name}" in key for key in job.FILES))
        self.assertEqual(self.header()["action_tokens"], [10533, 27083])

    def test_protocol_and_prior_identity(self):
        for key, val in (("batch_size", 32), ("epochs", 42), ("order_seed_offset", 101)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.design = json.loads(job.PLAN.read_bytes())
                self.design["training"][key] = val
                self.header()
        self.design = json.loads(job.PLAN.read_bytes())
        self.sha["ce.pt"] = self.sha["dpo.pt"]
        with self.assertRaises(ValueError):
            self.header()

    def test_invalid_action_or_runtime(self):
        for tokens in (
            [0, 0],
            [0, 248046],
            [100, 999999],
            ["Go", "ask"],
            [3.1, 2],
            [True, 34],
            None,
        ):
            with self.assertRaises(ValueError):
                job.header(self.design, self.sha, job.SEALED, "d" * 64, tokens)
        for k in ("../", "../a" * 16, "x" * 32, "00", "ABCDEF".ljust(32, "A")):
            with self.assertRaises(ValueError):
                job.folder(k)
        self.assertEqual(job.folder("b" * 32).name, "b" * 32)

    def test_sidecar_must_bind_hashes_and_rows(self):
        with tempfile.TemporaryDirectory() as f:
            root = Path(f).resolve()
            receipt = self.header()
            m = root / "source.json"
            m.write_text(json.dumps(receipt))
            with self.assertRaises(ValueError):
                job.verify(root, job.sha(m), "wrong")
            alt = copy.deepcopy(receipt)
            alt["row_order"] = []
            m.write_text(json.dumps(alt))
            with self.assertRaises(ValueError):
                job.verify(root, job.sha(m), job.STUDY)
            with self.assertRaises(ValueError):
                job.verify(root, "e" * 64, job.STUDY)
