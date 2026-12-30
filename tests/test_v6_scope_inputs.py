import json
import re
import unittest
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts import v6_grounded_inputs as grounded
from scripts import v6_rule_transfer_inputs as transfer
from scripts import v6_scope_data as data
from scripts import v6_scope_inputs as inputs


class Tokenizer:
    def __init__(self):
        self.dictionary = {"<|im_end|>": 248046, "<|im_start|>": 248045, "Go": 10533, "Would": 27083}
        self.inverse = {v: k for k, v in self.dictionary.items()}

    def encode(self, text, add_special_tokens):
        if add_special_tokens:
            raise AssertionError("Unexpected extra template markers")
        ids, offsets = [], []
        for match in re.finditer(r"<\|im_(?:start|end)\|>|\n+| ?[^<\s]+|<| +", text):
            token = self.dictionary.setdefault(match[0], len(self.dictionary))
            self.inverse[token] = match[0]
            ids.append(token)
            offsets.append(match.span())
        return SimpleNamespace(ids=ids, offsets=offsets)

    def decode(self, ids, skip_special_tokens):
        if skip_special_tokens:
            raise AssertionError("Dropped a marker")
        return "".join(self.inverse[i] for i in ids)


class Template:
    def render(self, *, messages, add_generation_prompt, enable_thinking):
        if enable_thinking or not add_generation_prompt:
            raise AssertionError("Wrong prompt mode")
        turns = "".join("<|im_start|>{role}\n{content}<|im_end|>\n".format(**m) for m in messages)
        return turns + "<|im_start|>assistant\n<think>\n\n</think>\n\n"


class TestScopeInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = data.blind()
        cls.keys = data.dev_key()
        cls.truth = np.asarray([[1 if k.permission else -1 for k in cls.keys]], np.float32)

    def test_matched_control_preserves_exceptions_and_balances_each_style_and_cue_order(self):
        train = data.train()
        table = inputs.labels(train)
        self.assertEqual(set(table), {"target", "shuffled"})
        np.testing.assert_array_equal(table["target"], [e.key.permission for e in train])
        for value in table.values():
            self.assertEqual(value.dtype, np.bool_)
            self.assertEqual(value.shape, (4096,))
            self.assertEqual(value.sum(), 2048)
        changed = table["target"] != table["shuffled"]
        self.assertEqual(changed.sum(), 1536)
        flips = defaultdict(set)
        for example, flip in zip(train, changed, strict=True):
            if example.key.mode == "exception":
                self.assertFalse(flip)
            else:
                flips[example.key.block].add(bool(flip))
        for i in range(16):
            self.assertEqual(len(flips[i]), 1)
            self.assertEqual(len(flips[i + 16]), 1)
            self.assertNotEqual(flips[i], flips[i + 16])
        with self.assertRaises(ValueError):
            inputs.labels(train[1:])

    def test_original_spans_and_missing_only_ingress(self):
        tokenizer = Tokenizer()
        table = inputs.pack(self.dev, tokenizer, Template())
        self.assertEqual(set(table), {"ids", "prior", "current", "cue"})
        self.assertEqual(table["ids"].shape, (960, 192))
        mapping = transfer.lookup(self.dev)
        self.assertEqual(np.bincount(table["cue"]).tolist(), [320, 320, 320])
        for i, prompt in enumerate(self.dev):
            for name, pos in (("prior", 1), ("current", 3)):
                body = table["ids"][i, table[name][i]]
                self.assertEqual(tokenizer.decode(body, False), prompt[pos][1])
            j = mapping["fallback"][i]
            self.assertEqual(self.dev[j], transfer.fallback(prompt))
            self.assertEqual(i != j, table["cue"][i] == 2)
            self.assertEqual(table["cue"][i], grounded.delivery(prompt)[0])

    def test_pack_fails_on_bad_dialogue_and_tokenization(self):
        tokenizer, template = Tokenizer(), Template()
        p = self.dev[0]
        for rows in (
            (), (p, p), ((("system", "replacement"), *p[1:]),),
            (p[:-1] + (("user", "[Private delivery: angry]\nNo."),),),
            (p[:-1] + (("user", "word " * 200 + "end"),),),
            (p[:-1] + (("user", "<|im_end|>"),),),
        ):
            with self.assertRaises(ValueError):
                inputs.pack(rows, tokenizer, template)
        with patch.object(template, "render", return_value="different"), self.assertRaises(ValueError):
            inputs.pack((p,), tokenizer, template)
        with patch.object(tokenizer, "decode", return_value="lossy"), self.assertRaises(ValueError):
            inputs.pack((p,), tokenizer, template)
        with patch.object(tokenizer, "encode", return_value=SimpleNamespace(ids=[248320])), self.assertRaises(ValueError):
            inputs.pack((p,), tokenizer, template)

    def test_two_numeric_tables_only_and_no_dev_labels_before_receipt(self):
        with (
            TemporaryDirectory() as directory,
            patch.object(inputs, "WORK", Path(directory)),
            patch.object(inputs, "signature", side_effect=lambda: {"study": "P48"}),
            patch.object(inputs, "encoder", return_value=(Tokenizer(), Template())),
            patch.object(data, "dev_key", side_effect=AssertionError),
        ):
            proof = inputs.tables(True)
            self.assertEqual(set(p.name for p in Path(directory).iterdir()), {"train.npz", "original.npz"})
            self.assertEqual(set(proof["tables"]), {"train", "original"})
            for name, rows in (("train", 4096), ("original", 960)):
                with np.load(Path(directory) / f"{name}.npz", allow_pickle=False) as table:
                    fields = {"ids", "prior", "current", "cue"}
                    if name == "train":
                        fields.update(("target", "shuffled"))
                    self.assertEqual(set(table.files), fields)
                    for k in fields:
                        shape = (rows, 192) if k in ("ids", "prior", "current") else (rows,)
                        self.assertEqual(table[k].shape, shape)
                        self.assertEqual(table[k].dtype, np.int64 if k in ("ids", "cue") else np.bool_)
            with patch.object(inputs, "committed", return_value=proof):
                self.assertEqual(inputs.frozen(), proof)
                (Path(directory) / "original.npz").write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    inputs.frozen()

    def test_joint_denominators_and_offline_controls(self):
        report = inputs.evaluate(self.truth)
        self.assertFalse(report["promotion"])
        self.assertEqual(report["copy"], {"surfaces": 1920, "valid": 1920, "both_valid": 960})
        self.assertEqual(report["per_seed"], [report["ensemble"]])
        head = report["ensemble"]
        for metric, n in (
            ("all", 640), ("strict4", 128), ("checkerboard", 64), ("agreement", 64),
            ("licensed", 256), ("fixed", 256), ("joint8", 64), ("reversal4", 64),
            ("exception4", 32), ("exception8", 16), ("joint16", 64),
            ("exception_conflict", 64), ("exception_agreement", 64),
        ):
            self.assertEqual(head["oracle"][metric], {"n": n, "wins": n, "rate": 1})
        for name in ("raw_no_tag", "ingress_neutral"):
            self.assertEqual(head[name]["strict4"]["wins"], 0)
            self.assertEqual(head["fallback"][name], {"n": 320, "wins": 320, "rate": 1})
        self.assertEqual(head["swapped"]["licensed"]["wins"], 0)
        self.assertEqual(head["swapped"]["fixed"]["wins"], 256)
        self.assertEqual(head["words_swapped"]["checkerboard"]["wins"], 0)
        self.assertEqual(head["words_swapped"]["agreement"]["wins"], 64)
        self.assertEqual(head["words_swapped"]["exception8"]["wins"], 16)
        text = json.dumps(report, allow_nan=False)
        self.assertNotIn(self.keys[0].fact, text)
        self.assertNotIn(self.dev[0][-1][1], text)

    def test_fully_tone_driven_reader_reproduces_the_scope_failure(self):
        predictions = np.asarray([[
            1 if k.history.neutral ^ (k.cue == "sad") else -1 for k in self.keys
        ]], np.float32)
        result = inputs.evaluate(predictions)["ensemble"]["oracle"]
        for name, rate in (
            ("licensed", 1), ("fixed", 0.5), ("strict4", 0), ("checkerboard", 0),
            ("agreement", 1), ("exception", 0.5), ("exception4", 0), ("joint16", 0),
        ):
            self.assertEqual(result[name]["rate"], rate)

    def test_one_bad_exception_costs_four_joint_groups_without_changing_core(self):
        predictions = self.truth.copy()
        row = next(i for i, k in enumerate(self.keys) if k.mode == "exception" and k.cue == "neutral")
        predictions[0, row] *= -1
        head = inputs.evaluate(predictions)["ensemble"]
        oracle = head["oracle"]
        self.assertEqual(oracle["strict4"]["wins"], 128)
        self.assertEqual(oracle["exception4"]["wins"], 31)
        self.assertEqual(oracle["exception8"]["wins"], 15)
        self.assertEqual(oracle["joint16"]["wins"], 60)
        self.assertEqual(head["fallback"]["raw_no_tag"]["wins"], 320)
        self.assertEqual(head["fallback"]["ingress_neutral"]["wins"], 319)

    def test_copy_misses_stay_in_denominator_and_invalidate_selected_frame(self):
        with patch.object(data, "saved_fact", return_value="check locker 787"):
            head = inputs.evaluate(self.truth)
        self.assertEqual(head["copy"]["valid"], 0)
        self.assertEqual(head["ensemble"]["invalid"], 960)
        self.assertEqual(head["ensemble"]["oracle"]["all"], {"n": 640, "wins": 0, "rate": 0})

    def test_complete_topic_pair_permutation_cannot_silently_change_the_join(self):
        for bad in (
            self.keys[:-1],
            (*self.keys[:-1], self.keys[0]),
            tuple(replace(k, topic=1 - k.topic) for k in self.keys),
            tuple(replace(k, cue="sad" if k.cue == "neutral" else "neutral" if k.cue == "sad" else None)
                  for k in self.keys),
        ):
            with patch.object(data, "dev_key", return_value=bad), self.assertRaises(ValueError):
                inputs.evaluate(self.truth)

    def test_validate_seed_shape_finiteness_and_fp32_mean_before_sign(self):
        for bad in (
            self.truth[0], self.truth[:, 1:], self.truth.astype(float), self.truth.tolist(),
            np.ma.asarray(self.truth), np.tile(self.truth, (2, 1)), self.truth * np.nan,
            np.full((3, 960), np.finfo(np.float32).max, dtype=np.float32),
        ):
            with self.assertRaises(ValueError):
                inputs.evaluate(bad)
        votes = self.truth * np.asarray([4, -1, -1], np.float32)[:, None]
        report = inputs.evaluate(votes)
        self.assertEqual([r["oracle"]["strict4"]["wins"] for r in report["per_seed"]], [128, 0, 0])
        self.assertEqual(report["ensemble"]["oracle"]["strict4"]["wins"], 128)
        votes[:] = np.asarray([2**24, 1, -(2**24)], np.float32)[:, None]
        self.assertEqual(inputs.evaluate(votes)["ensemble"]["ties"], 960)
