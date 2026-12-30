import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import run_v6_fact_pointer as job
from scripts import run_v6_prefix_reuse as base
from scripts import v6_fact_pointer as engine
from scripts import v6_fact_pointer_inputs as inputs
from scripts import v6_fact_pointer_report as report


RUN = "a" * 32
ADAPTER = {
    "parameters": 36864, "tokens": 44208, "updates": 256,
    "order": engine.digest(np.tile(np.arange(1024, dtype=np.int64), (2, 1))),
    "initial": "1" * 64, "final": "2" * 64, "epoch_mean_ce": [1.0, 0.5], "max_grad_norm": 2.0,
}


class RegistrationTests(unittest.TestCase):
    def test_pinned_contract(self):
        self.assertEqual(job.sha(inputs.PLAN), inputs.PROTOCOL)
        self.assertEqual(job.PROTOCOL, inputs.PROTOCOL)
        plan = json.loads(inputs.PLAN.read_bytes())
        for path, pin in plan["pinned"].items():
            self.assertEqual(job.sha(Path(path)), pin)
        self.assertEqual(plan["backbone"]["p46_job"], job.P46)
        self.assertEqual(plan["backbone"]["p43_readers"], job.ASSETS["readers.pt"])
        self.assertEqual(plan["backbone"]["p46_hinted"], job.ASSETS["hinted.pt"])
        self.assertEqual(plan["pointer"]["ridge"], engine.RIDGE)
        self.assertEqual(plan["generation"]["arms"], list(engine.ARMS))
        self.assertEqual(plan["generation"]["stops"], list(engine.STOPS))
        self.assertEqual(plan["resource"]["timeout_s"], job.TIMEOUT)
        self.assertEqual(job.BASE, base.BASE)
        self.assertFalse(plan["promotion"])

    def test_only_numeric_inputs_and_needed_code(self):
        self.assertEqual({p for p in job.FILES if not p.endswith(".py")}, {
            "train.npz", "dev.npz", "readers.pt", "hinted.pt",
        })
        self.assertNotIn("v6_free_reply_data.py", job.FILES)
        self.assertNotIn("v6_fact_pointer_inputs.py", job.FILES)
        self.assertNotIn("v6_fact_pointer_report.py", job.FILES)
        self.assertNotIn("v6_free_reply_judge.py", job.FILES)
        self.assertNotIn("v6_free_reply_score.py", job.FILES)

    def test_malformed_job_and_extra_uploads_rejected(self):
        files = dict.fromkeys(job.FILES, "b" * 64) | job.ASSETS
        for value in ("../foo", "a" * 33, "z" * 32, None):
            with self.assertRaises(ValueError):
                job.folder(value)
        for changed in ({"key.json": "c" * 64}, {"hinted.pt": "3" * 64}, {"dev.npz": "?"}):
            with self.assertRaises(ValueError):
                job.header(RUN, files | changed, "a" * 64, ADAPTER)


def packet(split):
    n = engine.N[split]
    ids = np.full((n, 192), -1, np.int64)
    ids[:, :9] = 1
    prior = np.zeros_like(ids, bool)
    prior[:, 1:4] = True
    cards = np.full((3, 2, 256), -1, np.int64)
    cards[:, :, :2] = np.arange(6).reshape(3, 2, 1)
    result = {
        "ids": ids, "cue": np.zeros(n, np.int64),
        "prior": prior, "clause": prior, "current": np.roll(prior, 4, axis=1),
        "plans": np.broadcast_to(cards, (n, 3, 2, 256)),
    }
    if split == "dev":
        return result | {"baseline": result["plans"][:, 0]}
    refs = np.full((n, 2, 48), -1, np.int64)
    refs[:, :, :9] = 1
    refs[:, 1, 0] = 2
    refs[:, :, 9] = engine.STOPS[0]
    refs[:812, :, 9:11] = [1, engine.STOPS[0]]
    return result | {
        "targets": refs, "fold": np.repeat(np.arange(4), 256),
        "state": np.tile(np.repeat(np.arange(3), [96, 96, 64]), 4),
    }


def trial(train, dev):
    def generate(arm, row):
        path = np.full(48, -1, np.int64)
        path[:2] = [10 + row, engine.STOPS[0]]
        return path, (7, 2, 10)

    weights = np.zeros((5, 1025, 3), np.float64)
    weights[:, -1, 2] = 1
    raw = engine.singletons(generate, 64)
    raw.update(orders=np.tile(np.arange(1024, dtype=np.int64), (2, 1)), weights=weights)
    metrics = dict.fromkeys(engine.PHASES, 3000)
    for split, table in (("train", train), ("dev", dev)):
        n = engine.N[split]
        raw[split + "_action"] = np.ones((3, n), np.float32)
        raw[split + "_scores"] = np.tile(np.array([[0, 0, 1]], np.float32), (n, 1))
        metrics[split + "_feature_sha"] = "6" * 64
        metrics[split + "_prompt_sha"] = engine.digest(engine.views(table, raw, split))
    metrics["weights_sha"] = engine.digest(weights)
    return raw, metrics


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.root = self.tmp / "d36"
        self.inputs = self.tmp / "assets"
        self.inputs.mkdir()
        self.staged = {name: self.inputs / name for name in job.FILES}
        for name, path in self.staged.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name)
        self.enterContext(patch.multiple(
            job, FILES=self.staged, HERE=self.staged[job.HERE.name], ROOT=self.root,
            PRED=self.tmp / "predictions.json", RESULT=self.tmp / "result.json",
            ASSETS={name: job.sha(self.staged[name]) for name in job.ASSETS},
        ))
        self.enterContext(patch.object(job, "signature", self.header))
        self.execute = self.enterContext(patch("scripts.v6_study_job.execute"))

    def header(self, ident):
        return job.header(ident, {name: job.sha(path) for name, path in self.staged.items()}, "a" * 64, ADAPTER)

    def test_input_generation_and_exact_replay_without_opening_key(self):
        from scripts import v6_free_reply_data as data

        train, dev = packet("train"), packet("dev")
        labels, folds = train.pop("state"), train.pop("fold")
        seal = self.tmp / "inputs.json"
        examples = [
            data.Example((
                ("system", "S"), ("user", "New task here 111 or 222, recorded. Rule."),
                ("assistant", "Okay."), ("user", "Ready?"),
            ), ("start " + n, "next " + n)) for n in np.array(["111", "222", ""])[labels]
        ]
        self.enterContext(patch.multiple(
            inputs, ROOT=self.root, INPUTS=seal, committed=job.sha,
            signature=lambda: {"study": "D36"}, partition=lambda *args: (folds, list(range(64))),
            pack=lambda p, split, *args: dict(train if split == "train" else dev),
        ))
        self.enterContext(patch.multiple(
            data, train=lambda: examples, blind=lambda: (), dev_key=lambda: self.fail("key opened early"),
        ))
        self.enterContext(patch.multiple(
            inputs.p46, encoder=lambda: (None, None), pack_targets=lambda *args: train["targets"],
        ))
        job.main(["--prepare"])
        job.main(["--verify-inputs"])
        self.assertEqual(inputs.frozen(), job.sha(seal))
        self.assertNotIn("state", json.loads(seal.read_bytes())["tables"]["dev"])
        (self.root / "dev.npz").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "tables"):
            inputs.frozen()

    def test_preview_stages_and_validates_without_running(self):
        job.main(["--preview"])
        self.execute.assert_not_called()
        self.assertFalse(self.root.exists())

    def test_t4_auto_launch_once(self):
        with patch.object(job, "replay", return_value=({"complete_sha": "a" * 64}, {})):
            job.main(["--launch"])
            with self.assertRaises(FileExistsError):
                job.main(["--launch"])
        self.execute.assert_called_once()
        cmd = self.execute.call_args.args[0]
        self.assertEqual(cmd[:6], ["colab-pool", "run", "--account", "auto", "--gpu", "T4"])
        self.assertEqual(cmd.count("--upload"), len(set(Path(k).parts[0] for k in job.FILES)) + 1)
        self.assertIn("--download-on-fail", cmd)
        self.assertFalse(job.PRED.exists())

    def test_modified_file_after_staging_fails_closed(self):
        marker = self.inputs / "source.json"
        base.write(marker, self.header(RUN))
        pin = job.sha(marker)
        job.verify(self.inputs, RUN, job.STUDY, pin)
        self.staged["inkling_duplex/grounded.py"].write_text("changed")
        with self.assertRaisesRegex(ValueError, "source mismatch"):
            job.verify(self.inputs, RUN, job.STUDY, pin)

    def test_uncommitted_or_changed_prediction_cannot_open_key(self):
        key = self.enterContext(patch.object(report.data, "dev_key", side_effect=AssertionError))
        base.write(job.PRED, {"job": RUN})
        with patch("scripts.v6_prosem.committed", side_effect=ValueError("uncommitted")):
            with self.assertRaisesRegex(ValueError, "uncommitted"):
                job.score(False)
        with patch("scripts.v6_prosem.committed", side_effect=job.sha), patch.object(
            job, "replay", return_value=({"job": RUN, "changed": True}, {}),
        ):
            with self.assertRaisesRegex(ValueError, "seal"):
                job.score(False)
        key.assert_not_called()
        self.assertFalse(job.RESULT.exists())

    def test_freeze_replay_and_tamper(self):
        train, dev = packet("train"), packet("dev")
        old = self.tmp / "prior"
        old.mkdir()
        np.savez(old / "train.npz", direct=train["plans"][:, 0, 0], permission=train["plans"][:, 0, 1])
        self.enterContext(patch.object(inputs.p46, "WORK", old))
        np.savez_compressed(self.staged["train.npz"], **train)
        np.savez_compressed(self.staged["dev.npz"], **dev)
        raw, metrics = trial(train, dev)
        run = job.folder(RUN)
        run.mkdir(parents=True)
        base.write(run / "source.json", self.header(RUN))
        np.savez(run / "measurements.npz", **raw)
        (run / "pointer.pt").write_text("stub")
        base.write(run / "complete.json", {
            "job": RUN, "study": job.STUDY, "source": job.sha(run / "source.json"), "backbone": job.BASE,
            "device": "Tesla T4", "torch": "2.10.0+cu130", "transformers": job.VERSION,
            "numpy": "2.1.0", "metrics": metrics, "training": ADAPTER | {"final": "3" * 64},
            "outputs": {name: job.sha(run / name) for name in job.OUTPUTS},
            "load_ns": 300, "peak_bytes": 512, "elapsed_ns": 50000,
        })
        with patch.object(report.data, "dev_key", side_effect=AssertionError):
            job.main(["--freeze", RUN])
        proof = json.loads(job.PRED.read_bytes())
        self.assertEqual(proof["summary"]["fit"]["target_tokens"], 44208)
        self.assertEqual(proof["summary"]["predicted_none_swap_identity_rows"], 64)
        self.assertEqual(proof["summary"]["reader"]["dev"]["replay_tokens"], 144)
        self.assertEqual(proof["summary"]["pointer"]["training_oof"]["correct"], 256)
        self.assertNotIn("paths", proof["summary"])
        with self.assertRaises(FileExistsError):
            job.freeze(RUN)
        (run / "pointer.pt").write_text("different")
        with self.assertRaisesRegex(ValueError, "receipt"):
            job.replay(RUN)

    def test_numeric_proof_rejects_reordered_rows_changed_scores_and_false_no_op(self):
        train, dev = packet("train"), packet("dev")
        raw, metrics = trial(train, dev)
        for name, key, value in (
            ("orders", (0, 0), 3), ("weights", (1, 0, 0), 1), ("dev_scores", (0, 2), 0),
            ("dev_action", (0, 0), -5), ("paths", (2, 5, 0), 90), ("train_action", (1, 3), np.nan),
        ):
            modified = raw | {name: raw[name].copy()}
            modified[name][key] = value
            with self.assertRaises(ValueError, msg=name):
                engine.check(train, dev, modified, ADAPTER, metrics, ADAPTER)

    def test_verify_requires_committed_result_and_exact_reproduction(self):
        record = {"job": RUN, "assessment": {"primary": {"net_strict_saved": 2}}}
        with patch.object(report, "grade", return_value=record):
            job.main(["--score"])
            with patch("scripts.v6_prosem.committed", side_effect=ValueError("uncommitted")):
                with self.assertRaisesRegex(ValueError, "uncommitted"):
                    job.main(["--verify"])
            with patch("scripts.v6_prosem.committed", side_effect=job.sha):
                job.main(["--verify"])
                job.RESULT.write_text("{}")
                with self.assertRaisesRegex(ValueError, "replay"):
                    job.main(["--verify"])
