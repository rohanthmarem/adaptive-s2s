import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from scripts import p116_ab_rating as ab
from scripts import v6_reply_lora_confirm as p116
from scripts import v6_reply_lora_confirm_gpu as worker


class TestP116Confirm(unittest.TestCase):
    def test_plan_matches_p115_recipe_and_seeds(self):
        plan = p116.load_plan()
        p115_plan = json.loads(Path(plan["source_p115_plan"]).read_bytes())
        self.assertEqual(plan["id"], "P116")
        self.assertEqual(plan["study"], worker.STUDY)
        self.assertEqual(plan["seeds"]["all"], [25105, 25205, 25305])
        self.assertEqual(plan["training"]["lora_lr"], p115_plan["training"]["lora_lr"])
        self.assertEqual(plan["training"]["bridge_lr"], p115_plan["training"]["bridge_lr"])
        self.assertEqual(plan["training"]["clock_drop_prob"], 0.0)
        self.assertEqual(plan["command_replay"]["loss_weight"], 0.25)

    def test_seed_plan_updates_both_seeds(self):
        plan = p116.load_plan()
        s2 = worker.seed_plan(plan, 25205)
        self.assertEqual(s2["training"]["seed"], 25205)
        self.assertEqual(s2["lora"]["seed"], 25205)
        self.assertEqual(plan["training"]["seed"], 25105)

    def test_rohanth_panel_groups_under_single_speaker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wave = np.zeros(16000, dtype=np.float32)
            for spk in ("spk_01", "spk_02"):
                (root / spk).mkdir()
                for sid, *_ in p116.ROHANTH_SCRIPTS:
                    sf.write(root / spk / f"{sid}_firm.wav", wave, 16000)
                    sf.write(root / spk / f"{sid}_tentative.wav", wave, 16000)
            panel = p116.build_rohanth_panel(root)
            self.assertEqual(len(panel["clips"]), 32)
            self.assertEqual(len(panel["pairs"]), 16)
            self.assertEqual(panel["held_speakers"], ["rohanth"])
            self.assertEqual({c["speaker"] for c in panel["clips"]}, {"rohanth"})

    def test_ravdess_panel_strictly_filters_fold_minus_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = root / "clip.wav"
            sf.write(audio, np.zeros(16000, dtype=np.float32), 16000)
            meta = [
                {"corpus": "ravdess", "speaker": "ravdess_a01", "fold": 0},
                {"corpus": "ravdess", "speaker": "ravdess_a21", "fold": -1},
            ]
            manifest = [
                {"voice": "a01", "emotion": "neutral", "intensity": "normal", "sentence": 0, "repetition": 1, "file": str(audio)},
                {"voice": "a01", "emotion": "angry", "intensity": "strong", "sentence": 0, "repetition": 1, "file": str(audio)},
                {"voice": "a21", "emotion": "neutral", "intensity": "normal", "sentence": 0, "repetition": 1, "file": str(audio)},
                {"voice": "a21", "emotion": "angry", "intensity": "strong", "sentence": 0, "repetition": 1, "file": str(audio)},
                {"voice": "a21", "emotion": "sad", "intensity": "strong", "sentence": 0, "repetition": 1, "file": str(audio)},
                {"voice": "a21", "emotion": "sad", "intensity": "normal", "sentence": 0, "repetition": 1, "file": str(audio)},
            ]
            meta_p = root / "meta.json"
            man_p = root / "manifest.json"
            meta_p.write_text(json.dumps(meta))
            man_p.write_text(json.dumps(manifest))
            panel = p116.build_ravdess_panel(man_p, meta_p)
            self.assertEqual(panel["held_speakers"], ["ravdess_a21"])
            self.assertEqual(len(panel["clips"]), 3)
            self.assertEqual(len(panel["pairs"]), 2)
            self.assertEqual(len(panel["expressive_pairs"]), 1)

    def test_ab_rating_score_clusters_speakers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            key = {
                "items": {
                    "000": {"a": "late16", "b": "timing", "panel": "cremad", "speaker": "s1", "delivery": "angry"},
                    "001": {"a": "timing", "b": "late16", "panel": "cremad", "speaker": "s2", "delivery": "sad"},
                    "002": {"a": "late16", "b": "timing", "panel": "rohanth", "speaker": "rohanth", "delivery": "firm"},
                }
            }
            key_p = root / "key.json"
            key_p.write_text(json.dumps(key))
            rdir = root / "ratings"
            rdir.mkdir()
            (rdir / "r1.json").write_text(
                json.dumps(
                    {
                        "answers": {
                            "000": {"choice": "a", "feeling": "angry"},
                            "001": {"choice": "b", "feeling": "sad"},
                            "002": {"choice": "same", "feeling": "firm"},
                        }
                    }
                )
            )
            rep = ab.score_ratings(key_p, rdir)
            self.assertEqual(rep["overall"]["decided"], 2)
            self.assertEqual(rep["overall"]["late16_wins"], 2)
            self.assertEqual(rep["overall"]["ties"], 1)
            self.assertTrue(rep["overall"]["meets_success_bar"])


if __name__ == "__main__":
    unittest.main()
