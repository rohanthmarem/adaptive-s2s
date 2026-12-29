import copy
import unittest

from scripts import run_v6_tone_fusion as job


class Request(unittest.TestCase):
    def setUp(self):
        self.parent = {
            "study": "tone_readout",
            "hardware": {"gpu": "T4"},
            "tokenizer": {},
            "files": {
                "initial_tone.npz": "a",
                "dev_tone.npz": "b",
                "train_tone.npz": "c",
                "settings.json": "d",
                "inputs.json": "e",
                "v6_tone_gpu.py": "f",
            },
        }
        self.files = {key: "aa" for key in job.EXTRA}
        self.files.update(job.WEIGHTS)

    def build(self):
        return job.request(self.parent, self.files, "ab" * 32)

    def test_blind(self):
        before = copy.deepcopy(self.parent)
        head = self.build()
        self.assertEqual(self.parent, before)
        self.assertEqual(head["trainer"], self.files[job.HERE.name])
        self.assertEqual(
            set(head["files"]), set(self.parent["files"]) - {"train_tone.npz"} | set(self.files)
        )
        self.assertEqual(head["files"]["p40.pt"], job.WEIGHTS["p40.pt"])
        self.assertEqual(head["study"], "tone_fusion")
        self.assertNotIn("parent", head)

    def test_wrong_parent(self):
        self.parent["study"] = "tone_attention"
        with self.assertRaises(ValueError):
            self.build()

    def test_private_and_missing_sources(self):
        for key in ("local_tone.npz", "eval.json", "order.npy", "context.pt", "labels.npz"):
            with self.subTest(key=key):
                self.parent["files"][key] = "v"
                with self.assertRaises(ValueError):
                    self.build()
                del self.parent["files"][key]
                self.files[key] = "v"
                with self.assertRaises(ValueError):
                    self.build()
                del self.files[key]
        del self.parent["files"]["dev_tone.npz"]
        with self.assertRaises(ValueError):
            self.build()

    def test_swapped_states(self):
        self.files["p40.pt"] = self.files["p36.pt"]
        with self.assertRaises(ValueError):
            self.build()

    def test_boundaries(self):
        for key in ("", "a", "a" * 33, "_" * 32, "../" + "b" * 32, False):
            with self.assertRaises(ValueError):
                job.folder(key)
        k = "a" * 32
        self.assertEqual(job.folder(k), job.WORK / "runs" / k)
