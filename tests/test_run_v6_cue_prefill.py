import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts import run_v6_cue_prefill as job
from test_v6_cue_prefill import packet, synthetic


RUN = "1" * 32


class RegistrationTests(unittest.TestCase):
    def test_plan_and_prior_sources_are_locked(self):
        self.assertEqual(job.sha(job.PLAN), job.PROTOCOL)
        plan = json.loads(job.PLAN.read_bytes())
        self.assertEqual(plan["panel"]["rows"], [0, 36, 72])
        self.assertEqual(plan["timing"]["timeout_s"], job.TIMEOUT)
        self.assertEqual(plan["panel"]["p40_job"], job.P40)
        self.assertEqual(plan["panel"]["adapter_sha256"], job.CONTEXT)
        self.assertEqual(plan["panel"]["archive_sha256"], job.DEV)
        for name, pin in plan["pins"].items():
            self.assertEqual(job.sha(Path(name)), pin, name)
        self.assertNotIn(job.ARCHIVE, job.FILES.values())

    def test_only_selected_rows_and_no_targets_materialized(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / "dev.npz"
            values = np.full((73, 224), -1, np.int64)
            values[:, :3] = np.array([[248045, i, 248046] for i in range(73)])
            np.savez(path, prompts=values, targets=np.array(["forbidden"], dtype=object))
            with patch.object(job, "DEV", job.sha(path)):
                self.assertEqual(job.selected(path), packet())
                path.write_bytes(path.read_bytes() + b"x")
                with self.assertRaisesRegex(ValueError, "archive"):
                    job.selected(path)

    def test_invalid_run_identifier_or_adapter_refused(self):
        for value in ("../", "x" * 32, "a" * 31, None):
            with self.assertRaises(ValueError):
                job.folder(value)
        with self.assertRaisesRegex(ValueError, "upload set"):
            job.header(RUN, {name: "1" * 64 for name in (*job.FILES, "prompts.bin")})


class ControllerTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        sources = {k: root / "synthetic" / k for k in job.FILES}
        for name, path in sources.items():
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(name.encode())
        self.enterContext(patch.multiple(
            job, HERE=sources[job.HERE.name], FILES=sources, CONTEXT=job.sha(sources["context.pt"]),
            ROOT=root / "runs", RESULT=root / "result.json",
            uuid=SimpleNamespace(uuid4=lambda: SimpleNamespace(hex=RUN)),
        ))
        hashes = {name: job.sha(p) for name, p in sources.items()}
        hashes["prompts.bin"] = hashlib.sha256(packet()).hexdigest()
        self.header = job.header(RUN, hashes)
        self.enterContext(patch.object(job, "signature", return_value=(self.header, packet())))
        self.out = job.folder(RUN)
        self.handler = self.enterContext(patch("scripts.v6_study_job.execute", side_effect=self.synthetic_worker))

    def synthetic_worker(self, command):
        self.assertEqual(command[:7], ["colab-pool", "run", "--account", "auto", "--gpu", "T4", "--session"])
        self.assertEqual(command[7], "cueprefill-" + RUN[:8])
        self.assertEqual(command[command.index("--timeout") + 1], "1200")
        self.assertIn("--download-on-fail", command)
        self.assertFalse(any("dev_tone" in str(value) or "target" in str(value) for value in command))
        root = Path(command[command.index("--upload") + 1].split(":/content/")[0]).parent.resolve()
        self.assertEqual((root / "prompts.bin").read_bytes(), packet())
        self.assertEqual(job.verify(root, RUN, job.STUDY, command[-1]), self.header)
        report = self.out / "receipt.json"
        report.write_bytes(job.encode(synthetic()))
        info = {
            "job": RUN, "study": job.STUDY, "source": command[-1],
            "receipt": job.sha(report), "device": "Tesla T4", "torch": "2.14.1+cu130",
            "backbone": job.BASE, "context": job.CONTEXT, "transformers": job.VERSION,
            "load_ns": 80, "peak_bytes": 2**31, "reserved_bytes": 3 * 2**30, "elapsed_ns": 31 * 10**9,
        }
        (self.out / "complete.json").write_bytes(job.encode(info))

    def test_stage_aggregate_freeze_verify_and_no_repeat(self):
        job.main(["--preview"])
        self.handler.assert_not_called()
        self.assertFalse(self.out.exists())
        job.main(["--device", "t4", "--launch"])
        self.handler.assert_called_once()
        job.main(["--freeze", RUN])
        proof = json.loads(job.RESULT.read_bytes())
        self.assertEqual(proof["summary"]["exact"]["tokens"], 12)
        self.assertNotIn("ids", json.dumps(proof))
        with patch("scripts.v6_prosem.committed", side_effect=job.sha):
            job.main(["--verify"])
            job.RESULT.write_bytes(job.RESULT.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "differs"):
                job.main(["--verify"])
        for argv in (["--freeze", RUN], ["--launch"]):
            with self.assertRaises(FileExistsError):
                job.main(argv)
        self.handler.assert_called_once()

    def test_even_rehashed_evidence_is_checked(self):
        job.launch(False)
        report = self.out / "receipt.json"
        done = self.out / "complete.json"
        proof = json.loads(report.read_bytes())
        proof["records"][1]["trials"][2]["C"]["route"] = "native"
        report.write_bytes(job.encode(proof))
        with self.assertRaisesRegex(ValueError, "provenance"):
            job.replay(RUN)
        data = json.loads(done.read_bytes())
        data["receipt"] = job.sha(report)
        done.write_bytes(job.encode(data))
        with self.assertRaisesRegex(ValueError, "Corrupted"):
            job.replay(RUN)

    def test_refuse_edited_upload_and_links(self):
        job.launch(False)
        src = self.out / "source.json"
        old = src.read_bytes()
        src.write_bytes(old + b" ")
        with self.assertRaisesRegex(ValueError, "inputs"):
            job.replay(RUN)
        src.write_bytes(old)
        (self.out / "extra").symlink_to(src)
        with self.assertRaisesRegex(ValueError, "directory"):
            job.replay(RUN)
