import copy
import json
import unittest
from pathlib import Path

from scripts import run_v6_tone_attention as job


class TestAttention(unittest.TestCase):
    def setUp(self):
        self.recipe = json.loads(
            Path("experiments/encoder_v6/tone_attention_plan.json").read_bytes()
        )
        self.p = {"study": "tone_readout", "files": {"train_tone.npz": "a", "dev_tone.npz": "b"}}
        self.hash = {name: "c" * 64 for name in job.EXTRA}

    def test_remote(self):
        settings = job.extract(self.recipe)
        self.assertEqual(set(settings), {"training", "stops", "cap", "rows"})
        self.assertEqual(settings["training"], self.recipe["training"])
        out = job.extend(self.p, self.hash, settings, "d" * 64)
        self.assertEqual(set(out["files"]), set(self.hash) | set(self.p["files"]))
        self.assertEqual(out["trainer"], self.hash[job.HERE.name])
        self.assertEqual(out["parent"], self.p)
        self.assertNotIn("components", json.dumps(out))

    def test_disallow_extra_inputs(self):
        for extra in ({"local_tone.npz": "d"}, {"answers": "c"}):
            with self.assertRaises(ValueError):
                job.extend(self.p, self.hash | extra, {}, "c" * 64)
        for update in ({"study": "wrong"}, {"files": self.hash}):
            with self.assertRaises(ValueError):
                job.extend(self.p | update, self.hash, {}, "c" * 64)
        for key in ("..", "/", "0" * 31, "A" * 32):
            with self.assertRaises(ValueError):
                job.folder(key)
        self.assertEqual(job.folder("9" * 32).name, "9" * 32)

    def test_training_check(self):
        record = {
            "queries": 271,
            "steps": 813,
            "rows": 3252,
            "tokens": 366609,
            "ordinary": 363357,
            "stops": 3252,
            "movement": {"A": 1, "B": 1, "G": 1, "total": 3**0.5},
            "grad_norm": 0.5,
            "peak_grad": 1,
            "loss": 1.2,
            "nll": 1.1,
            "stop_nll": 1,
            "ordinary_nll": 1.11,
            "token_nll": 1.11,
        }
        job.check_fit(record, "context", 122203)
        for name in (
            "queries",
            "steps",
            "rows",
            "tokens",
            "ordinary",
            "stops",
            "loss",
            "nll",
            "stop_nll",
            "peak_grad",
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                job.check_fit(record | {name: 0}, "context", 122203)
        with self.assertRaises(ValueError):
            job.check_fit(record, "shared", 122203)
        for letter in "ABG":
            value = copy.deepcopy(record)
            value["movement"][letter] = 0
            with self.assertRaises(ValueError):
                job.check_fit(value, "shuffled", 122203)
        with self.assertRaises(ValueError):
            job.check_fit(record | {"grad_norm": float("nan")}, "shuffled", 122203)

    def test_protocol(self):
        for section, key, value in (
            ("training", "epochs", 1),
            ("training", "queries", 270),
            ("dev", "cap", 193),
            ("dev", "rows", 72),
            ("training", "stop_weight", 0),
            ("training", "rank", 8),
        ):
            plan = copy.deepcopy(self.recipe)
            plan[section][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                job.extract(plan)
