import copy
import json
import tempfile
import unittest
from pathlib import Path

from scripts import run_v6_reversal as job


class Controller(unittest.TestCase):
    def setUp(self):
        self.plan = json.loads(Path("experiments/encoder_v6/reversal_plan.json").read_bytes())
        self.files = {k: "a" * 64 for k in job.FILES}
        self.hdr = job.header(self.plan, self.files, "b" * 64, "c" * 64)

    def test_transfer_list(self):
        self.assertEqual(
            {k for k in self.hdr["files"] if not k.endswith(".py")}, {"train.npz", "dev.npz"}
        )
        self.assertEqual(self.hdr["trainer"], self.files["run_v6_reversal.py"])
        self.assertEqual(self.hdr["study"], "reversal_speech_policy")
        self.assertNotIn("v6_reversal_data.py", self.hdr["files"])
        for name in ("dev_labels.npz", "extra.py", "../outside"):
            with self.assertRaises(ValueError):
                job.header(self.plan, self.files | {name: "c" * 64}, "a" * 64, "d" * 64)
        with self.assertRaises(ValueError):
            job.header(self.plan, self.files | {"dev.npz": "0"}, "a" * 64, "d" * 64)
        with self.assertRaises(ValueError):
            job.folder("../notahash")

    def test_protocol(self):
        for group, key, value in (
            ("backbone", "dtype", "bfloat16"),
            ("fit", "dpo_beta", 0.25),
            ("inference", "queries", [160] * 5),
            ("fit", "updates_per_epoch", 10),
            ("runtime", "account", "mac"),
            ("numerical", "greedy", 32),
        ):
            plan = copy.deepcopy(self.plan)
            plan[group][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                job.header(plan, self.files, "a" * 64, "b" * 64)

    def test_staged_checksums_and_refusal(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name).resolve()
            files = {}
            for k in self.files:
                p = root / k
                p.parent.mkdir(exist_ok=True, parents=True)
                p.write_bytes(k.encode())
                files[k] = job.sha(p)
            src = root / "source.json"
            head = job.header(self.plan, files, "b" * 64, "c" * 64)
            src.write_text(json.dumps(head))
            self.assertEqual(job.verify(root, job.sha(src), job.STUDY), head)
            with self.assertRaises(ValueError):
                job.verify(root, "0" * 64, job.STUDY)
            (root / "dev.npz").write_bytes(b"edited")
            with self.assertRaises(ValueError):
                job.verify(root, job.sha(src), job.STUDY)
            (root / "dev.npz").write_bytes(b"dev.npz")
            head["experiment"]["fit"]["lr"] = 0.005
            src.write_text(json.dumps(head))
            with self.assertRaises(ValueError):
                job.verify(root, job.sha(src), job.STUDY)
