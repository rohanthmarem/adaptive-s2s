import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import run_v6_rule_transfer as job


def plans():
    return tuple(json.loads(k.read_bytes()) for k in (job.PLAN, job.READER))


class Launch(unittest.TestCase):
    def setUp(self):
        self.plan, self.reader = plans()
        self.files = {k: "1" * 64 for k in job.FILES} | job.ASSETS

    def head(self):
        return job.header(self.plan, self.reader, self.files, "8" * 64)

    def test_blind_transfer_and_timing_payload_only(self):
        got = self.head()
        self.assertEqual(got["action_tokens"], [10533, 27083])
        self.assertEqual(got["model"], self.plan["prior"]["base"])
        self.assertEqual(
            {k for k in got["files"] if not k.endswith(".py")},
            {
                "original.npz",
                "no_rule.npz",
                "speed.npz",
                "train.npz",
                "readers.pt",
                "first.pt",
                "ce.pt",
                "dpo.pt",
            },
        )
        self.assertEqual(got["files"]["readers.pt"], self.plan["prior"]["readers"])
        self.assertEqual(got["files"]["train.npz"], self.plan["prior"]["train_sha"])
        self.assertEqual(
            got["files"]["speed.npz"],
            json.loads(job.PLAN.with_name("grounded_inputs.json").read_bytes())["tables"][
                "original"
            ]["sha"],
        )
        self.assertFalse(
            any("data.py" in k or "inputs.py" in k or "score.py" in k for k in got["files"])
        )

    def test_disallow_asset_or_protocol_replacement(self):
        for key in list(job.ASSETS) + ["lookup.npz", "rule_transfer_data.py"]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                job.header(self.plan, self.reader, self.files | {key: "7" * 64}, "8" * 64)
        for plan, reader in (
            (self.plan | {"version": True}, self.reader),
            (self.plan, self.reader | {"training": {}}),
        ):
            with self.assertRaises(ValueError):
                job.header(plan, reader, self.files, "8" * 64)
        for k in ("v6_grounded_extract.py", "inkling_duplex/rule_reader.py"):
            with self.assertRaises(ValueError):
                job.header(
                    self.plan,
                    self.reader,
                    {n: v for n, v in self.files.items() if k != n},
                    "8" * 64,
                )

    def test_verify_rejects_modified_or_linked_stage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            paths = [root / key for key in job.FILES]
            for p in paths:
                p.parent.mkdir(exist_ok=True, parents=True)
                p.write_bytes(p.name.encode())
            self.files = {key: job.sha(root / key) for key in job.FILES}
            with patch.object(job, "ASSETS", {k: self.files[k] for k in job.ASSETS}):
                meta = self.head()
                marker = root / "source.json"
                marker.write_text(json.dumps(meta))
                digest = job.sha(marker)
                self.assertEqual(job.verify(root, digest, job.STUDY), meta)
                fake = root / "duplicate"
                fake.write_bytes(paths[-1].read_bytes())
                paths[-1].unlink()
                paths[-1].symlink_to(fake)
                with self.assertRaises(ValueError):
                    job.verify(root, digest, job.STUDY)
                paths[-1].unlink()
                paths[-1].write_bytes(b"broken")
                with self.assertRaises(ValueError):
                    job.verify(root, digest, job.STUDY)

    def test_reject_unknown_id(self):
        for key in ("", "a" * 31, "E" * 32, "../" + "7" * 29, "x" * 32):
            with self.assertRaises(ValueError):
                job.folder(key)
        self.assertEqual(job.folder("6" * 32).name, "6" * 32)
