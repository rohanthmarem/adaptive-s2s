import json
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.reasoning_direct_store import digest, encode
from scripts.reasoning_first_data import PIN
from scripts.reasoning_first_job import artifact, blob, chain, limits, valid_sources


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        self.memory = {}
        self.source = {"src/example.py": blob(b"abc")}
        self.memory["example.py"] = b"abc"
        self.execution = "7" * 40
        self.inventory = dict(stage="inventory", passed=True, protocol=PIN, stable_seconds=10.0,
                              summary={"rows": 10581, "ticks": 93311})
        self.clock = dict(stage="train_clock", passed=True, protocol=PIN, inventory=digest(self.inventory),
                          summary={"ordered": 10581, "members": 128})
        self.store("inventory/receipt.json", self.inventory)
        self.store("train_clock/receipt.json", self.clock)
        self.first = self.store("train_inventory.json", {"inventory": {"command": "", **self.inventory, "stable_seconds": 10},
                                                          "clock": {"command": "", **self.clock}})
        self.fit = self.lock("fit", self.first)
        self.dev = self.lock("dev_clock", self.fit)
        self.play = self.lock("play", self.dev)

    def store(self, name, value):
        data = encode(value)
        self.memory[name] = data
        return blob(data)

    def lock(self, stage, previous, **overrides):
        result = dict(stage=stage, passed=True, protocol=PIN, previous=previous, execution=self.execution,
                      artifacts={"head.npz": digest({"sealed": True})})
        result.update(overrides)
        self.store(stage + "/receipt.json", result)
        return self.store(stage + ".json", dict(result=result, sha256=digest(result)))

    def read(self, path):
        path = Path(path)
        key = path.parent.name + "/" + path.name if path.name == "receipt.json" else path.name
        return self.memory[key]

    def check(self, stage, previous):
        with patch("scripts.reasoning_first_job.raw", side_effect=self.read):
            return chain(stage, self.execution, previous)

    def test_full_chain_never_opens_artifacts(self):
        self.assertEqual(set(self.check("score", self.play)), {"fit", "dev_clock", "play"})
        self.assertEqual(self.check("fit", self.first), {})
        self.assertEqual(set(self.check("play", self.dev)), {"fit", "dev_clock"})

    def test_fail_closed_on_wrong_stage_failed_result_and_uncommitted_change(self):
        with self.assertRaises(ValueError):
            self.check("play", self.fit)
        with self.assertRaises(ValueError):
            self.check("test", self.play)
        bad = self.lock("fit", self.first, passed=False)
        with self.assertRaises(ValueError):
            self.check("dev_clock", bad)
        different = self.lock("fit", self.first, execution="e" * 40)
        with self.assertRaises(ValueError):
            self.check("dev_clock", different)
        self.lock("fit", self.first)
        self.memory["fit/receipt.json"] += b" "
        with self.assertRaises(ValueError):
            self.check("score", self.play)

    def test_bad_clock_dependency_does_not_unlock_fit(self):
        record = json.loads(self.memory["train_inventory.json"])
        record["clock"]["inventory"] = "a" * 64
        with self.assertRaises(ValueError):
            self.check("fit", self.store("train_inventory.json", record))
        self.memory["inventory/receipt.json"] += b" "
        self.store("train_inventory.json", {"inventory": {"command": "", **self.inventory},
                                           "clock": {"command": "", **self.clock}})
        with self.assertRaises(ValueError):
            self.check("fit", blob(self.memory["train_inventory.json"]))

    def test_artifact_bytes_are_checked_at_point_of_use(self):
        locks = self.check("dev_clock", self.fit)
        with patch("scripts.reasoning_first_job.raw", side_effect=self.read):
            self.memory["head.npz"] = encode({"sealed": True})
            self.assertEqual(artifact(locks, "fit", "head.npz"), self.memory["head.npz"])
            self.memory["head.npz"] += b"x"
            with self.assertRaises(ValueError):
                artifact(locks, "fit", "head.npz")

    def test_source_pin_and_resource_ceilings(self):
        self.assertEqual(blob(b"abc"), "f2ba8f84ab5c1bce84a7b441cb1959cfc7093b7f")
        with patch("scripts.reasoning_first_job.raw", side_effect=self.read):
            valid_sources(self.source)
            self.memory["example.py"] = b"abd"
            with self.assertRaises(ValueError):
                valid_sources(self.source)
        self.assertEqual(limits("fit")[2:], (180, 330))
        self.assertEqual(limits("dev_clock")[2:], (30, 128))
        self.assertEqual(limits("play")[2:], (180, 330))
        self.assertEqual(limits("score")[2:], (75, 210))
        with self.assertRaises(ValueError):
            limits("held")
