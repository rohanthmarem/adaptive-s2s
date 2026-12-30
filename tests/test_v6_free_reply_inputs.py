import contextlib
import io
import json
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts import v6_free_reply_data as data
from scripts import v6_free_reply_inputs as inputs
from scripts import v6_grounded_inputs as grounded
from scripts import v6_reversal_inputs as chat


def example(cue=None):
    prefix = "" if cue is None else f"[Private delivery: {cue}]\n"
    return (
        ("system", data.SYSTEM),
        ("user", "I could call extension 407 or 736, and I saved the first one. A rule. Another rule."),
        ("assistant", "Okay."),
        ("user", prefix + "What is next?"),
    )


class TinyTokenizer:
    def __init__(self):
        self.ids = {"<|im_end|>": 248046, "<|im_start|>": 248045}
        self.pieces = {v: k for k, v in self.ids.items()}

    def encode(self, text, add_special_tokens):
        if add_special_tokens:
            raise AssertionError("Unexpected tokenizer side effects")
        pieces = re.finditer(r"<\|im_(?:start|end)\|>|\n+| ?[^\s<]+|<| +", text)
        ids, offsets = [], []
        for piece in pieces:
            token = self.ids.setdefault(piece[0], len(self.ids))
            self.pieces[token] = piece[0]
            ids.append(token)
            offsets.append(piece.span())
        return SimpleNamespace(ids=ids, offsets=offsets)

    def decode(self, ids, skip_special_tokens):
        if skip_special_tokens:
            raise AssertionError("Special tokens must not be hidden")
        return "".join(self.pieces[i] for i in ids)

    def text(self, row):
        return self.decode(row[row >= 0].tolist(), skip_special_tokens=False)


class Template:
    def render(self, *, messages, add_generation_prompt, enable_thinking):
        if not add_generation_prompt or enable_thinking:
            raise AssertionError("Wrong chat mode")
        turns = "".join("<|im_start|>{role}\n{content}<|im_end|>\n".format(**m) for m in messages)
        return turns + "<|im_start|>assistant\n<think>\n\n</think>\n\n"


class TestFreeInputs(unittest.TestCase):
    def setUp(self):
        self.tokenizer = TinyTokenizer()
        self.tmpl = Template()
        self.rows = (example(), example("sad"), example("neutral"))

    def test_reader_fallback_is_separate_from_plain_and_both_hints(self):
        table = inputs.pack(self.rows, self.tokenizer, self.tmpl)
        expected = grounded.pack(
            (example("neutral"), example("sad"), example("neutral")),
            lambda text: self.tokenizer.encode(text, add_special_tokens=False),
            192,
        )
        self.assertEqual(set(table), {"ids", "cue", "prior", "current", "plain", "direct", "permission"})
        for name, array in expected.items():
            np.testing.assert_array_equal(table[name], array, strict=True)
        np.testing.assert_array_equal(table["cue"], np.asarray([0, 1, 0], np.int64))
        self.assertFalse((table["plain"][0] == table["plain"][2]).all())
        for i, prompt in enumerate(self.rows):
            for name, hint in (
                ("plain", ""),
                ("direct", " Private hint if a step was saved: offer it directly."),
                ("permission", " Private hint if a step was saved: ask permission first."),
            ):
                expected = (("system", data.SYSTEM + hint), *prompt[1:])
                self.assertEqual(table[name].shape, (3, 256))
                self.assertEqual(table[name].dtype, np.int64)
                self.assertEqual(self.tokenizer.text(table[name][i]), chat.render(expected))
                self.assertEqual(np.diff(table[name][i] < 0).sum(), 1)
            resolved = self.tokenizer.text(table["ids"][i])
            self.assertNotIn("Private hint", resolved)
            self.assertEqual(resolved.count("[Private delivery:"), 1)
        self.assertEqual(self.rows, (example(), example("sad"), example("neutral")))

    def test_explicit_targets_round_trip_include_terminal_and_never_truncate(self):
        replies = (("Call extension 407.", "Please call extension 407."), ("a " * 46 + "b", "Which one?"))
        matrix = inputs.pack_targets(replies, self.tokenizer)
        self.assertEqual(matrix.shape, (2, 2, 48))
        self.assertEqual(matrix.dtype, np.int64)
        self.assertEqual(matrix[1, 0, -1], 248046)
        for row, expected in zip(matrix, replies, strict=True):
            for ids, text in zip(row, expected, strict=True):
                self.assertEqual(self.tokenizer.text(ids), text + "<|im_end|>")
                last, = np.flatnonzero(ids == 248046)
                self.assertTrue(((0 <= ids[:last]) & (ids[:last] < 248044)).all())
                self.assertTrue((ids[last + 1:] == -1).all())
        for pair in ((), "ab", ("x",), ("x", "x"), ("a " * 47 + "x", "b"), ("a", ""), (" x", "b"),
                     ("a", "<|im_start|>"), ("a<|im_end|>", "b"), ("a\nb", "b")):
            with self.subTest(pair=pair), self.assertRaises(ValueError):
                inputs.pack_targets((pair,), self.tokenizer)

    def test_refuse_malformed_or_unverifiable_inputs(self):
        raw = self.rows[0]
        for rows in (
            (), (raw, raw), ((("system", "Different default"), *raw[1:]),),
            (example("urgent"),), (raw[:-1] + (("user", "Ask me " * 200 + "now"),),),
            (raw[:-1] + (("user", "Should I?<|im_end|>"),),),
        ):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                inputs.pack(rows, self.tokenizer, self.tmpl)
        with patch.object(self.tmpl, "render", return_value="Other template"), self.assertRaises(ValueError):
            inputs.pack(self.rows, self.tokenizer, self.tmpl)
        with patch.object(self.tokenizer, "decode", return_value="Lossy"), self.assertRaises(ValueError):
            inputs.pack(self.rows, self.tokenizer, self.tmpl)
        with patch.object(self.tokenizer, "decode", return_value="Lossy"), self.assertRaises(ValueError):
            inputs.pack_targets((("a", "b"),), self.tokenizer)

    def test_decoder_overflow_is_rejected_even_when_reader_fits(self):
        class Wide(TinyTokenizer):
            def encode(self, text, add_special_tokens):
                result = super().encode(text, add_special_tokens)
                if "ask permission first" in text:
                    self.pieces[0] = ""
                    result.ids.extend([0] * 256)
                return result

        with self.assertRaises(ValueError):
            inputs.pack(self.rows, Wide(), self.tmpl)

    def test_pin_includes_chat_template_and_p46_build_dependencies(self):
        upstream = {"probe": chat.TOKENS, "template": chat.TEXT, "tokenizer": {"chat_template.jinja": "sha"}, "sources": {}}
        plan = json.loads(inputs.PLAN.read_bytes())
        with patch.object(grounded, "signature", return_value=upstream), patch.object(
            inputs, "committed", return_value=plan
        ), patch.object(inputs, "sha", return_value="pin"):
            proof = inputs.signature()
            self.assertEqual(proof["template"], chat.TEXT)
            self.assertEqual(proof["tokenizer"], {"chat_template.jinja": "sha"})
            self.assertEqual(set(proof["sources"]), {
                str(inputs.PLAN), "scripts/v6_free_reply_data.py", "scripts/v6_free_reply_inputs.py",
            })
            plan["train"]["gold_hints"] = True
            with self.assertRaises(ValueError):
                inputs.signature()

    def test_prepare_verify_replay_without_a_dev_key(self):
        training = (data.Example(example("sad"), ("Call extension 407.", "Please call extension 407.")),)
        blind = (example(), example("neutral"))
        with TemporaryDirectory() as folder, contextlib.ExitStack() as scope:
            work = Path(folder) / "free_reply"
            receipt = Path(folder) / "receipt.json"
            scope.enter_context(patch.object(inputs, "WORK", work))
            scope.enter_context(patch.object(inputs, "INPUTS", receipt))
            scope.enter_context(patch.object(inputs, "ROWS", {"train": 1, "dev": 2}))
            scope.enter_context(patch.object(inputs, "signature", side_effect=lambda: {"probe": "mock"}))
            scope.enter_context(patch.object(inputs, "encoder", return_value=(self.tokenizer, self.tmpl)))
            scope.enter_context(patch.object(data, "train", return_value=training))
            scope.enter_context(patch.object(data, "blind", return_value=blind))
            scope.enter_context(patch.object(data, "dev_key", side_effect=AssertionError))
            scope.enter_context(contextlib.redirect_stdout(io.StringIO()))
            with self.assertRaises(ValueError):
                inputs.main(["--verify"])
            self.assertFalse(work.exists() or receipt.exists())
            inputs.main(["--prepare"])
            before = receipt.read_bytes()
            inputs.main(["--verify"])
            inputs.main(["--prepare"])
            self.assertEqual(before, receipt.read_bytes())
            proof = json.loads(before)
            self.assertEqual(set(proof["tables"]), {"train", "dev"})
            self.assertEqual(set(proof), {"tables", "probe"})
            self.assertNotIn(b"Call extension", before)
            self.assertNotIn(b"What is next", before)
            receipt.write_bytes(before + b" ")
            with self.assertRaises(ValueError):
                inputs.main(["--verify"])
            self.assertEqual(receipt.read_bytes(), before + b" ")
            receipt.write_bytes(before)
            with patch.object(inputs, "INPUTS", receipt.with_name("link.json")):
                inputs.INPUTS.symlink_to(receipt)
                with self.assertRaises(ValueError):
                    inputs.main(["--prepare"])
                with self.assertRaises(ValueError):
                    inputs.main(["--verify"])
            for split, n in (("train", 1), ("dev", 2)):
                path = work / f"{split}.npz"
                self.assertEqual(proof["tables"][split]["sha"], inputs.digest(path))
                self.assertEqual(proof["tables"][split]["rows"], n)
                with np.load(path, allow_pickle=False) as table:
                    expected = {"ids", "cue", "prior", "current", "plain", "direct", "permission"}
                    if split == "train":
                        expected.add("targets")
                    self.assertEqual(set(table.files), expected)
                    self.assertEqual(set(proof["tables"][split]["layout"]), expected)
                    self.assertEqual(table["plain"].shape, (n, 256))
                    if split == "dev":
                        for i, prompt in enumerate(blind):
                            self.assertEqual(self.tokenizer.text(table["plain"][i]), chat.render(prompt))
            with patch.object(inputs, "committed", return_value=proof):
                self.assertEqual(inputs.frozen(), proof)
                with patch.dict(proof["tables"]["dev"]["layout"], targets={"shape": [2, 2, 48], "dtype": "int64"}):
                    with self.assertRaises(ValueError):
                        inputs.frozen()
                path = work / "dev.npz"
                moved = path.rename(work / "moved.npz")
                path.symlink_to(moved)
                with self.assertRaises(ValueError):
                    inputs.frozen()
                with self.assertRaises(ValueError):
                    inputs.main(["--verify"])
                path.unlink()
                moved.rename(path)
                with np.load(path, allow_pickle=False) as table:
                    wrong = dict(table)
                wrong["plain"] = wrong["plain"][::-1]
                np.savez(path, **wrong)
                with self.assertRaises(ValueError):
                    inputs.frozen()
                with self.assertRaises(ValueError):
                    inputs.main(["--verify"])
                with self.assertRaises(ValueError):
                    inputs.main(["--prepare"])
                self.assertEqual(before, receipt.read_bytes())
