import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from scripts import v6_tone_prompt as prompt


class Tokenizer:
    pad_token_id = 248044
    eos_token_id = 248046
    markers = {
        "<|im_start|>": 248045,
        "<|im_end|>": 248046,
        "<|endoftext|>": 248044,
        "<think>": 248060,
        "</think>": 248061,
    }

    def convert_tokens_to_ids(self, token):
        return self.markers[token]

    def encode(self, text, *, add_special_tokens):
        if add_special_tokens:
            raise AssertionError
        ids = []
        while text:
            marker = next((tag for tag in self.markers if text.startswith(tag)), None)
            if marker:
                ids.append(self.markers[marker])
                text = text[len(marker) :]
            else:
                ids.append(ord(text[0]))
                text = text[1:]
        return ids

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        if (
            tokenize is not False
            or add_generation_prompt is not True
            or enable_thinking is not False
            or [m["role"] for m in messages] != ["system", "user"]
            or messages[-1]["content"]
        ):
            raise AssertionError
        return (
            "<|im_start|>system\n" + messages[0]["content"]
            + "<|im_end|>\n<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n"
            + "<think>\n\n</think>\n\n"
        )


def training():
    tokenizer = Tokenizer()
    ids = np.full((271, 224), -1, np.int64)
    first = tokenizer.encode(
        "<|im_start|>system\nYou are a helpful assistant. Respond directly to the user."
        "<|im_end|>\n<|im_start|>user\n",
        add_special_tokens=False,
    )
    last = tokenizer.encode(
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False
    )
    for i in range(12):
        row = first + [1000 + i, 1200, 1243] + last
        ids[i, : len(row)] = row
    refs = np.full((12, 4, 192), -1, np.int64)
    refs[..., 0] = np.arange(48).reshape(12, 4)
    refs[..., 1] = 74
    refs[..., 2] = 248046
    return ids, refs


def generations():
    output = np.full((4, 12, 5, 192), -1, np.int64)
    output[..., :2] = (12, 248046)
    return output


class TestInputs(unittest.TestCase):
    def test_system_only_with_original_order_and_no_answer_dependency(self):
        rows, refs = training()
        before = rows.copy()
        data, seal = prompt.build(rows, Tokenizer(), targets=refs)
        self.assertEqual(set(data), {"prompts", "lengths"})
        self.assertEqual(data["prompts"].shape, (4, 12, 256))
        self.assertEqual(data["lengths"].shape, (4, 12))
        self.assertTrue(prompt.verify_inputs(data, refs, seal))
        np.testing.assert_array_equal(rows, before)
        np.testing.assert_array_equal(data["prompts"][0, :, :224], rows[:12])
        self.assertTrue((data["prompts"][0, :, 224:] == -1).all())
        self.assertEqual(seal["reference_order"], ["neutral", "happy", "sad", "angry"])
        for i, original in enumerate(rows[:12]):
            suffix = original[original.tolist().index(248046) + 1 :]
            for variant, n in zip(data["prompts"][:, i], data["lengths"][:, i], strict=True):
                split = variant.tolist().index(248046) + 1
                np.testing.assert_array_equal(variant[split:n], suffix[suffix >= 0])
                self.assertTrue((variant[n:] == -1).all())
        other, unbound = prompt.build(rows, Tokenizer())
        np.testing.assert_array_equal(other["prompts"], data["prompts"])
        with self.assertRaises(ValueError):
            prompt.verify_inputs(other, refs, unbound)
        for swapped in (refs[::-1], refs[:, [1, 0, 2, 3]], refs[:, ::-1]):
            with self.assertRaises(ValueError):
                prompt.verify_inputs(data, swapped, seal)
        for key in data:
            with self.assertRaises(ValueError):
                prompt.verify_inputs(data | {key: data[key][[1, 0, 2, 3]]}, refs, seal)

    def test_reject_invalid_source_control_boundaries_and_clipping(self):
        rows, refs = training()
        for col, value in ((3, 0), (-1, 5), (6, -1), (0, 248044), (-2, -2)):
            changed = rows.copy()
            changed[0, col] = value
            with self.assertRaises(ValueError):
                prompt.build(changed, Tokenizer())
        for value in (-1, 248045, 248060, 248044, 248320):
            changed = rows.copy()
            changed[0, rows[0] == 1000] = value
            with self.assertRaises(ValueError):
                prompt.build(changed, Tokenizer())
        changed = rows.copy()
        changed[1] = changed[0]
        with self.assertRaises(ValueError):
            prompt.build(changed, Tokenizer())
        with self.assertRaises(ValueError):
            prompt.build(rows.astype(np.int32), Tokenizer())
        with self.assertRaises(ValueError):
            prompt.build(rows[:12], Tokenizer())
        with patch.object(prompt, "WIDTH", 105):
            with self.assertRaisesRegex(ValueError, "clipping"):
                prompt.build(rows, Tokenizer())
        with patch.object(Tokenizer, "eos_token_id", 248044):
            with self.assertRaises(ValueError):
                prompt.build(rows, Tokenizer())
        with patch.object(Tokenizer, "apply_chat_template", return_value="<think>"):
            with self.assertRaises(ValueError):
                prompt.build(rows, Tokenizer())
        for bad in (refs[:, [0, 0, 2, 3]], refs[:, :, :4], np.where(refs == 248046, 248044, refs)):
            with self.assertRaises(ValueError):
                prompt.build(rows, Tokenizer(), targets=bad)

    def test_prepare_local_only_checks_archive_and_tokenizer_first(self):
        rows, refs = training()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root / "train_tone.npz"
            targets = np.full((271, 4, 192), -1, np.int64)
            targets[:12] = refs
            np.savez(archive, prompts=rows, targets=targets, shuffled=np.zeros((271, 4), np.int64))
            vocab = root / "vocabulary"
            vocab.write_bytes(b"synthetic")
            cfg = {
                "population": {"train_sha256": hashlib.sha256(archive.read_bytes()).hexdigest()},
                "tokenizer": {vocab.name: hashlib.sha256(vocab.read_bytes()).hexdigest()},
            }
            api = Mock()
            api.from_pretrained.return_value = Tokenizer()
            self.enterContext(patch.object(prompt, "_registration", return_value=cfg))
            self.enterContext(patch.object(prompt, "TRAIN", archive))
            self.enterContext(patch.object(prompt, "TOKENIZER", root))
            self.enterContext(patch.dict("sys.modules", {"transformers": SimpleNamespace(AutoTokenizer=api)}))
            data, seal = prompt.prepare()
            self.assertTrue(prompt.verify_inputs(data, refs, seal))
            vocab.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "tokenizer"):
                prompt.prepare()
            archive.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "archive"):
                prompt.prepare()
            api.from_pretrained.assert_called_once_with(root, local_files_only=True, trust_remote_code=False)

    def test_registered_comparisons_are_training_only(self):
        plan = json.loads(prompt.PLAN.read_bytes())
        trace = json.loads(prompt.PLAN.with_name("tone_stop_trace_plan.json").read_bytes())
        self.assertEqual(plan["population"], trace["population"])
        self.assertEqual(plan["decode"], trace["decode"])
        self.assertEqual(plan["systems"], prompt.SYSTEMS)
        self.assertEqual(plan["arms"], list(prompt.ARMS))
        self.assertEqual(plan["comparison"]["primary"], ["spoken", "original"])
        self.assertFalse(plan["promote"])
        self.assertFalse(plan["population"]["validation_access"])


class TestAudit(unittest.TestCase):
    def test_registered_control_replay_and_equal_denominators(self):
        ids = np.full((4, 12, 5, 192), 11, np.int64)
        ids[:, 0, :, 47] = 248046
        ids[:, 0, :, 48:] = -1
        baseline = ids[0].copy()
        report = prompt.audit(ids, original=baseline)
        self.assertTrue(report["trace_counts_match"])
        self.assertEqual(report["trace_identical_paths"], 60)
        self.assertEqual(report["paths"], 240)
        self.assertFalse(report["promote"])
        for metric in report["vs_original"].values():
            self.assertEqual(metric["context"]["query_ties"], 12)
            self.assertEqual(metric["context"]["paths"], 48)
            self.assertEqual(metric["zero"]["paths"], 12)
            self.assertEqual(metric["context_minus_zero_delta"], 0)
        baseline[0, 1, 0] += 1
        drift = prompt.audit(ids, original=baseline)
        self.assertTrue(drift["trace_counts_match"])
        self.assertEqual(drift["trace_identical_paths"], 59)
        self.assertIsNone(prompt.audit(ids)["trace_identical_paths"])

    def test_paired_changes_and_empty_or_control_only_failures(self):
        ids = generations()
        ids[0, :3, 0] = 15
        ids[1, 3, 1, :2] = (248044, -1)
        ids[1, 4, 3, 0] = 248045
        ids[1, 0, 4] = 10
        report = prompt.audit(ids)
        spoken = report["arms"]["spoken"]
        self.assertEqual(spoken["context"]["empty"], 1)
        self.assertEqual(spoken["context"]["control"], 1)
        self.assertEqual(spoken["context"]["short_lexical_stop"], 46)
        self.assertEqual(spoken["all_four"], 10)
        self.assertEqual(report["arms"]["task"]["identical_context_pairs"], 72)
        comparison = report["vs_original"]["spoken"]
        values = comparison["context"]
        self.assertEqual((values["gained"], values["lost"], values["both"]), (3, 2, 43))
        self.assertEqual((values["query_wins"], values["query_losses"], values["query_ties"]), (3, 2, 7))
        self.assertAlmostEqual(values["lexical_stop_rate_delta"], 1 / 48)
        self.assertAlmostEqual(comparison["context_minus_zero_delta"], 5 / 48)
        self.assertEqual(comparison["zero"]["lost"], 1)
        json.dumps(report, allow_nan=False)

    def test_last_token_is_counted_and_capped_loops_are_preserved(self):
        ids = generations()
        ids[2, 0, 0, :] = 11
        ids[2, 1, 0, :-1] = 12
        ids[2, 1, 0, -1] = 248044
        result = prompt.audit(ids)["arms"]["task"]["context"]
        self.assertEqual(result["capped"], 1)
        self.assertEqual(result["endoftext"], 1)
        self.assertEqual(result["im_end"], 46)
        self.assertEqual(result["lexical_stop"], 47)
        self.assertEqual(result["issued"], 2 * 192 + 46 * 2)
        self.assertEqual(result["trigrams"], 190 + 189)
        self.assertEqual(result["repeated_trigrams"], 189 + 188)
        self.assertAlmostEqual(result["trigram_repetition"], 377 / 379)

    def test_reject_bad_generation_coverage_or_post_stop_tokens(self):
        ids = generations()
        for invalid in (ids[:, :-1], ids[:, :, :4], ids.astype(np.float32), np.ma.array(ids)):
            with self.assertRaises(ValueError):
                prompt.audit(invalid)
        for row in ((-1, -1, -1), (1, 2, -1), (1, 248046, 4), (248320, 248046, -1), (-2, 248044, -1)):
            changed = ids.copy()
            changed[3, 9, 4, :3] = row
            with self.assertRaises(ValueError):
                prompt.audit(changed)

    def test_reference_comparison_checks_order_and_optional_scores(self):
        rows, refs = training()
        data, seal = prompt.build(rows, Tokenizer(), targets=refs)
        ids = generations()
        scores = np.full((4, 12, 4), -2.0)
        scores[1] += 0.25
        report = prompt.compare(data, refs, seal, ids, teacher=scores)
        self.assertEqual(report["matched_logp"]["spoken"]["delta"], 0.25)
        self.assertEqual(report["arms"]["spoken"]["mean_abs_length_error"], 1.0)
        self.assertNotIn("matched_logp", prompt.compare(data, refs, seal, ids))
        with self.assertRaises(ValueError):
            prompt.compare(data, refs[::-1], seal, ids, teacher=scores)
        for bad in (scores[..., :3], -scores, scores * np.nan):
            with self.assertRaises(ValueError):
                prompt.compare(data, refs, seal, ids, teacher=bad)
