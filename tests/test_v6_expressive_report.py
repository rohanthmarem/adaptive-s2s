import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import v6_expressive_audio as audio
from scripts import v6_expressive_capture as cap
from scripts import v6_expressive_pairs as pairs
from scripts import v6_expressive_report as report
from scripts import v6_expressive_scores as scores
from scripts.v6_cache import digest


class ExpressoReport(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.inputs = self.root / "inputs.json"
        self.result = self.root / "test.json"
        self.committed_input = None
        self.enterContext(patch.object(report, "INPUTS", self.inputs))
        self.enterContext(patch.object(report, "RESULT", self.result))
        self.enterContext(patch.object(report, "committed", side_effect=self.checked))
        self.enterContext(patch.object(cap.features, "load", side_effect=AssertionError("Loaded a model")))
        self.enterContext(patch.object(audio, "iter_pcm", side_effect=AssertionError("Read live audio")))
        lines, records = [], []
        for actor in pairs.ACTORS:
            for i in (1, 2):
                for style in pairs.PANELS["extended"]:
                    uid = f"{actor}_{style}_{i:05d}"
                    lines.append(f"{uid}\tPrivate words {actor} number {i}.")
                    n = len(records)
                    records.append({
                        "uid_sha256": audio.sha(uid.encode()),
                        "pcm_sha256": audio.sha(f"wave{n}".encode()),
                        "native_sha256": audio.sha(f"native{n}".encode()),
                        "bytes_sha256": audio.sha(f"bytes{n}".encode()),
                        "samples": 16000 + n,
                        "position": [n // 3, 0, n % 3],
                    })
        raw = ("\n".join(lines) + "\n").encode()
        (self.root / "read_transcriptions.txt").write_bytes(raw)
        blob = hashlib.sha1(b"blob %d\0" % len(raw) + raw, usedforsecurity=False).hexdigest()
        self.enterContext(patch.dict(pairs.SPEC["transcripts"], bytes=len(raw), git_blob=blob))
        self.enterContext(patch.object(audio, "HELD", dict.fromkeys(pairs.PANELS, (2,) * 4)))
        self.enterContext(patch.object(cap, "COUNT", len(records)))
        _, source = audio.population(self.root)
        self.seal = audio.publish(self.root / audio.SEAL, {"source": source, "records": records})
        self.job = cap.Capture(self.seal, self.root)
        self.job.folder.mkdir()
        parity = {
            "batch_max_abs_logit": 0.0, "stream_max_abs_logit": 0.0, "stream_max_projection_mae": 0.0,
            "stream_max_feature_mae": 0.0, "top_choice_identical": True,
        }
        results = {k: {"small": parity, "pair": parity} for k in self.job.selected}
        self.parity = audio.publish(self.job.folder / "parity.json", {
            "source": self.job.source, "weights": "b" * 64, "results": results, "allow_batch": True,
        })
        for index, rows in enumerate(self.job.shards):
            arrays = cap.metadata(rows, True)
            for key, width in cap.VECTORS.items():
                arrays[key] = np.zeros((len(rows), width), np.float32)
            arrays["proof"] = cap.block_hash(arrays, self.parity, index)
            cap.save(self.job.path(index), arrays)
        self.index = self.job.finalize(self.parity)

    def checked(self, path):
        if path == self.inputs and digest(path) != self.committed_input:
            raise ValueError("Uncommitted input seal")
        return digest(path)

    def run_report(self, **kwargs):
        return report.run(self.seal, self.parity, self.index, root=self.root, **kwargs)

    def freeze(self):
        with patch.object(scores, "evaluate", side_effect=AssertionError("Premature scoring")):
            item = self.run_report(freeze=True)
        self.assertEqual(item["sha256"], digest(self.inputs))
        self.committed_input = item["sha256"]

    def test_replay_is_exact_with_zero_logits_and_no_model_or_audio_access(self):
        self.freeze()
        data = json.loads(self.inputs.read_bytes())
        self.assertEqual(data["recordings"], 32)
        self.assertEqual(data["panels"]["primary"]["groups"], 8)
        self.assertEqual(data["panels"]["primary"]["folds"]["ex03"]["train"], 6)
        self.assertEqual(len(data["shards"]), 12)
        self.assertEqual(set(data["arrays"]), set(cap.COLUMNS))
        self.assertEqual(self.run_report(freeze=True, verify=True)["sha256"], self.committed_input)
        created = self.run_report()
        saved = json.loads(self.result.read_bytes())
        self.assertEqual(saved["inputs_sha256"], self.committed_input)
        panel = saved["panels"]["extended"]
        self.assertEqual(panel["zero_shot"]["pair"]["speaker_mean"]["sad_vs_default"], 0.5)
        self.assertEqual(panel["learned_probe"]["small"]["speaker_mean"]["balanced_accuracy"], 0.25)
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            report.main(["--root", str(self.root), "--seal", self.seal, "--parity", self.parity,
                         "--index", self.index, "--verify"])
        self.assertEqual(json.loads(stdout.getvalue())["sha256"], created["sha256"])
        for content in (self.inputs.read_text(), self.result.read_text(), stdout.getvalue()):
            self.assertNotIn("Private words", content)
            self.assertNotIn("ex01_default_", content)
        with self.assertRaises(ValueError):
            self.run_report()
        self.result.write_bytes(self.result.read_bytes() + b" ")
        with self.assertRaises(ValueError):
            self.run_report(verify=True)

    def test_inputs_must_be_committed_and_identical_even_after_recommit(self):
        self.freeze()
        self.committed_input = None
        with self.assertRaises(ValueError):
            self.run_report()
        saved = json.loads(self.inputs.read_bytes())
        saved["panels"]["primary"]["folds"]["ex01"]["train_sha256"] = "1" * 64
        self.inputs.write_text(json.dumps(saved, sort_keys=True, separators=(",", ":")) + "\n")
        self.committed_input = digest(self.inputs)
        with self.assertRaises(ValueError), patch.object(scores, "evaluate", side_effect=AssertionError):
            self.run_report()
        self.assertFalse(self.result.exists())

    def test_wrong_stage_pins_and_corrupted_capture_are_rejected_before_freeze(self):
        for k in range(3):
            pins = [self.seal, self.parity, self.index]
            pins[k] = "a" * 64
            with self.subTest(stage=k), self.assertRaises(ValueError):
                report.run(*pins, root=self.root, freeze=True)
        with self.job.path(7).open("ab") as stream:
            stream.write(b"drift")
        with self.assertRaises(ValueError):
            self.run_report(freeze=True)
        self.assertFalse(self.inputs.exists())

    def test_fresh_fold_identity_not_just_equal_counts(self):
        original = scores.probes.split

        def swap(actors, families, speaker):
            train, held = original(actors, families, speaker)
            train[0], held[0] = held[0], train[0]
            return train, held

        with patch.object(scores.probes, "split", side_effect=swap), self.assertRaises(ValueError):
            self.run_report(freeze=True)
        self.assertFalse(self.inputs.exists())
