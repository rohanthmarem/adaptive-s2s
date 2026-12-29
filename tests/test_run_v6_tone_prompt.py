import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts import run_v6_tone_prompt as job
from scripts import v6_tone_prompt as prompts
from tests.test_v6_tone_prompt import Tokenizer, generations, training


class TrainingOnlyPromptTest(unittest.TestCase):
    def setUp(self):
        self.train, self.targets = training()
        self.data, self.seal = prompts.build(self.train, Tokenizer(), targets=self.targets)
        self.original = generations()[0]
        self.original[:11] = np.arange(192)
        self.generated = generations()
        self.generated[0] = self.original
        self.checks = [
            {"at_cap": count, "empty": 0, "generated_tokens": count * 192 + (60 - count) * 2}
            for count in (55, 0, 0, 0)
        ]

    def test_replay_does_not_write_other_training_prompts(self):
        copies = job.replacements(prompts, self.data, self.seal, self.train, self.targets)
        self.assertEqual(copies.shape, (4, 271, 224))
        self.assertTrue(np.array_equal(copies[0], self.train))
        self.assertTrue(np.array_equal(copies[:, :12], self.data["prompts"][:, :, :224]))
        for block in copies:
            self.assertTrue(np.array_equal(block[12:], self.train[12:]))
        copies[0] = 0
        self.assertEqual(self.train[0, 0], 248045)

    def test_no_clipping_to_original_width(self):
        self.data["prompts"][2, 0, :225] = np.concatenate(
            (
                [1] * (225 - self.data["lengths"][2, 0]),
                self.data["prompts"][2, 0, : self.data["lengths"][2, 0]],
            )
        )
        self.data["lengths"][2, 0] = 225
        self.seal = prompts._seal(self.data, self.targets)
        with self.assertRaises(ValueError):
            job.replacements(prompts, self.data, self.seal, self.train, self.targets)

    def test_guard_order_references_and_token_drift(self):
        for bad in (self.train[::-1], self.train[:10], self.train.astype(np.int32)):
            with self.assertRaises(ValueError):
                job.replacements(prompts, self.data, self.seal, bad, self.targets)
        with self.assertRaises(ValueError):
            job.replacements(prompts, self.data, self.seal, self.train, self.targets[::-1])
        self.data["prompts"][3, 2, 1] += 1
        with self.assertRaises(ValueError):
            job.replacements(prompts, self.data, self.seal, self.train, self.targets)

    def test_exact_stage_only_contains_prompt_numbers_and_lengths(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "test.npz"
            np.savez(path, **self.data)
            back = job.arrays(path, {"prompts", "lengths"})
            self.assertTrue(prompts.verify_inputs(back, self.targets, self.seal))
            np.savez(path, **self.data, targets=self.targets)
            with self.assertRaises(ValueError):
                job.arrays(path, {"prompts", "lengths"})

    def test_reconcile_original_requires_exact_tokens(self):
        record = job.reconcile(self.generated, self.original, self.checks)
        self.assertTrue(record["matched"])
        self.assertEqual(record["equal_paths"], 60)
        self.generated[0, 5, 3, 76] = 132
        record = job.reconcile(self.generated, self.original, self.checks)
        self.assertFalse(record["matched"])
        self.assertEqual(record["equal_paths"], 59)
        self.assertEqual(record["mismatches"], 1)

    def test_reconcile_rejects_extra_arm_bad_counts_and_padding(self):
        for wrong in (self.checks[::-1], self.checks * 2, self.checks[:3]):
            with self.assertRaises(ValueError):
                job.reconcile(self.generated, self.original, wrong)
        self.generated[3, 7, 2, 4] = 4
        with self.assertRaises(ValueError):
            job.reconcile(self.generated, self.original, self.checks)

    def test_signature_forbids_extra_inputs_or_forged_parent(self):
        base = {
            "study": "tone_stop_trace",
            "files": {"a": "b"},
            "parent": {"study": "tone_rollout"},
        }
        keys = {p: "a" * 64 for p in (job.HERE.name, job.PROMPT.name, job.PACK.name)}
        value = job.extend(base, keys, "b" * 64, self.seal)
        self.assertEqual(json.loads(json.dumps(value)), value)
        self.assertEqual(value["files"], keys | base["files"])
        self.assertEqual(value["parent"], base)
        for changed in (keys | {"dev.npz": "1"}, {job.PACK.name: "h"}):
            with self.assertRaises(ValueError):
                job.extend(base, changed, "b" * 64, self.seal)
        with self.assertRaises(ValueError):
            job.extend(base | {"study": "other"}, keys, "b" * 64, self.seal)
