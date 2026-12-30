import json
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import reasoning_audition as runner
from scripts import reasoning_audition_data as data
from scripts import reasoning_audition_design as design


class SilentTrainingCase(unittest.TestCase):
    def make(self, root, samples=41108, rate=16000, last=0):
        path = root / "take.wav"
        with wave.open(str(path), "wb") as stream:
            stream.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            stream.writeframes(bytes((samples - 1) * 2) + last.to_bytes(2, "little"))
        return {
            "corpus": "cremad",
            "fold": 0,
            "sentence_code": "TAI",
            "path": str(path),
        }

    def test_exclude_exact_silence_only(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name).resolve()
            self.assertTrue(data.empty_training_signal(self.make(root), root))
            self.assertFalse(data.empty_training_signal(self.make(root, last=1), root))
            for bad in (
                {"fold": 1},
                {"fold": -1},
                {"corpus": "ravdess"},
                {"sentence_code": "ITH"},
            ):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    data.empty_training_signal(self.make(root) | bad, root)
            for bad in ({"samples": 41107}, {"samples": 41109}, {"rate": 48000}):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    data.empty_training_signal(self.make(root, **bad), root)
            row = self.make(root)
            path = Path(row["path"])
            path.write_bytes(path.read_bytes()[:-4])
            with self.assertRaises(ValueError):
                data.empty_training_signal(row, root)

    def test_no_replacement_or_held_filter(self):
        grid = list(design.crema_grid(["cremad_a", "cremad_b"], ["TAI"]))
        names = sorted({n for row in grid for n in row[2:]})
        source = {n: i for i, n in enumerate(names)}
        records = [{"id": n, "fold": 0} for n in names]
        prior = design.inventory(grid, source, True)
        drop = names[1]
        with patch.object(
            data, "empty_training_signal", side_effect=lambda r: r["id"] == drop
        ):
            current = data.without_silence(grid, source, prior, records)
        self.assertEqual(len(current["pairs"]), 25)
        self.assertEqual(len(current["indices"]), 11)
        self.assertEqual(len(source), 12)
        self.assertNotIn(drop, current["names"])
        self.assertEqual(set(current["actors"]), set(prior["actors"]))
        np.testing.assert_array_equal(np.sort(current["shuffle"]), np.arange(11))
        self.assertTrue(np.all(current["shuffle"] != np.arange(11)))
        for value in (False, True):
            with (
                patch.object(data, "empty_training_signal", return_value=value),
                self.assertRaises(ValueError),
            ):
                data.without_silence(grid, source, prior, records)

    def test_metadata_before_any_vote_decode(self):
        row = {
            "id": "cremad_a_TAI_NEU_XX",
            "speaker": "cremad_a",
            "text": design.WORDS["TAI"] + ".",
            "corpus": "cremad",
            "n_ticks": 32,
            "fold": 0,
            "path": "data/delivery/audio/a_TAI_NEU_XX.wav",
            "sentence_code": "TAI",
            "soft_target": "forbidden",
        }
        raw = json.dumps([row]).encode()
        with patch.object(data, "train_audience", side_effect=AssertionError):
            records, owners, votes = data.projection(raw, parse_votes=False)
        self.assertEqual(owners, {"cremad_a": 0})
        self.assertFalse(votes)
        self.assertNotIn("soft_target", records[0])

    def test_new_attempt_bound_to_original_frame_and_veto(self):
        self.assertEqual(runner.receipt("project").name, "audition_b_project.json")
        self.assertNotIn("sealed/", str(runner.cache("training")))
        self.assertEqual(runner.scope("fit", "a", "b", "c", {})["study"], "P94B")
        self.assertEqual(runner.FRAME, Path("out/reasoning/audition/owner/frame.json"))
        with self.assertRaises(ValueError):
            runner.amendment("0" * 64)
