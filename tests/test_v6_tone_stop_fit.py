import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import v6_tone_stop_fit as study


class Alignment(unittest.TestCase):
    def setUp(self):
        self.targets = np.full((2, 4, 6), -1, np.int64)
        self.targets[:, :, :2] = [2, 4]
        self.targets[:, :, 2] = 248046
        self.targets[1, 3, 2:4] = [2, 248046]

    def test_terminal_positions_include_exactly_one_eos(self):
        self.assertEqual(study.lengths(self.targets), [[3] * 4, [3, 3, 3, 4]])

    def test_rejects_bad_terminal_or_padding_or_missing_variant(self):
        for seq in (
            [],
            [248046],
            [1, 248044],
            [1, 2, 3],
            [1, 248046, 248046],
            [1, -1, 248046],
            [1, 248076, 248046],
            [-2, 1, 248046],
        ):
            other = self.targets.copy()
            other[0, 0] = -1
            other[0, 0, : len(seq)] = seq
            with self.subTest(seq=seq), self.assertRaises(ValueError):
                study.lengths(other)
        for other in (self.targets[:, 1:], self.targets[0], self.targets.astype(np.int32)):
            with self.assertRaises(ValueError):
                study.lengths(other)

    def test_exact_reconciliation_required(self):
        table = study.lengths(self.targets)
        folds = [7, 2]
        expected = {"components": folds, "lengths": table}
        values = {"lengths": np.array(table)}
        with patch.object(study, "SHAPE", (2, 4, 2)):
            np.testing.assert_array_equal(study.join(values, expected), folds)
            for ids in ([7, 7], [7], [-1, 2], [0.0, 2], [True, 2]):
                with self.subTest(ids=ids), self.assertRaises(ValueError):
                    study.join(values, expected | {"components": ids})
            for invalid in (table[::-1], [[3] * 4] * 2, [[3.0] * 4, table[1]]):
                with self.assertRaises(ValueError):
                    study.join(values, expected | {"lengths": invalid})


class Transport(unittest.TestCase):
    def test_no_source_corpus_or_evaluation_material(self):
        cmd = study.command(Path("run"), "a" * 32, "f" * 64, Path("bank.npz"))
        self.assertEqual(cmd[:4], ["colab-pool", "run", "--account", "auto"])
        self.assertNotIn("--gpu", cmd)
        sources = [
            Path(cmd[i + 1].split(":")[0]).name for i, k in enumerate(cmd) if k == "--upload"
        ]
        self.assertCountEqual(sources, ["bank.npz", "tone_stop.py", "binding.json"])
        self.assertEqual(cmd[-2:], ["--compute", "f" * 64])
        self.assertNotIn("dev", repr(cmd))

    def test_worker_verifies_files_before_loading_arrays(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            (root / "bank.npz").write_bytes(b"bank")
            (root / "tone_stop.py").write_bytes(b"core")
            marker = root / "binding.json"
            marker.write_bytes(
                study.encode(
                    {"bank": study.sha(root / "bank.npz"), "core": study.sha(root / "tone_stop.py")}
                )
            )
            digest = study.sha(marker)
            self.assertIn("bank", study.verify_inputs(root, digest))
            for name in ("bank.npz", "tone_stop.py", "binding.json"):
                p = root / name
                original = p.read_bytes()
                p.write_bytes(original + b" ")
                with self.assertRaises(ValueError):
                    study.verify_inputs(root, digest)
                p.write_bytes(original)

    def test_two_runs_require_full_byte_equality(self):
        def fitted():
            return {"hidden": {"bias": 0.0}}, {"passed": False}

        with patch.object(study, "solve", side_effect=[fitted(), fitted()]) as solve:
            heads, detail = study.replicate({}, None)
            self.assertEqual(solve.call_count, 2)
            self.assertEqual((heads, detail), fitted())
        for altered in (
            ({"hidden": {"bias": -0.0}}, {"passed": False}),
            ({}, {"passed": False}),
            (fitted()[0], {"passed": True}),
        ):
            with (
                self.subTest(altered=altered),
                patch.object(study, "solve", side_effect=[fitted(), altered]),
                self.assertRaises(ValueError),
            ):
                study.replicate({}, None)

    def test_veto_invalid_scores(self):
        self.assertEqual(json.loads(study.encode({"z": 1})), {"z": 1})
        with self.assertRaises(ValueError):
            study.encode({"q": float("nan")})

    def test_checked_results_cannot_redirect(self):
        for job in ("0" * 31, "A" * 32, "/etc/passwd", "../x"):
            with self.assertRaises(ValueError):
                study.folder(job)
