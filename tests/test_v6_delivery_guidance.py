import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from scripts import v6_delivery_guidance as cg


def render(*, system_prompt, history, user_text, num_audio_tokens):
    start, middle, end = cg.data.FROZEN["audio_start_pad_end"]
    seq = [1 if system_prompt == cg.CFG["system"] else 2]
    if num_audio_tokens:
        seq.extend([start] + [middle] * num_audio_tokens + [end])
    return seq + list(user_text.encode())


class TestSchedule(unittest.TestCase):
    def test_only_audio_and_words(self):
        cases, rows = cg.schedule(["On time", "On time", "That was fast"], render)
        self.assertEqual(len(cases), 20)
        self.assertEqual(rows[0], rows[1])
        self.assertNotEqual(rows[0], rows[2])
        for ident, case in cases.items():
            self.assertEqual(cg.infer.key(case), ident)
            self.assertFalse(set(case) - {"text", "audio", "mode", "index"})
        for row in rows:
            self.assertEqual(row["steered"][0], row["text"])
            self.assertEqual(len(set(row["direct"] + row["steered"])), 10)
            for direct in row["direct"]:
                self.assertEqual(cases[direct]["audio"][0], 1)
            for prior in row["steered"][1:]:
                self.assertEqual(cases[prior]["audio"][0], 2)
                self.assertEqual(cases[prior]["text"][0], 1)
        for words in [[], [""], ["   "], [5]]:
            with self.assertRaises(ValueError):
                cg.schedule(words, render)
        with self.assertRaises(ValueError):
            cg.schedule(["o" * 400], render)
        with self.assertRaises(ValueError):
            cg.schedule(["Check"], lambda **k: [1])

    def test_uses_heard_embedding_and_shared_neutral_in_native_slots(self):
        cases, rows = cg.schedule(["Check"], render)
        m = Mock()
        m.generate.return_value = ([8, 9], 0.1, 0.4)
        original = object()
        prior = cg.generate(m, original, [9], cases[rows[0]["text"]])
        self.assertFalse(m.generate.call_args.kwargs)
        indexed = cg.generate(m, original, [9], cases[rows[0]["direct"][3]])
        self.assertEqual(prior, indexed)
        self.assertEqual(m.generate.call_args.kwargs["slots"].argmax(), 3)
        with patch.object(cg, "shifted", return_value=m.generate.return_value) as fn:
            guided = cg.generate(m, original, [9], cases[rows[0]["steered"][4]])
        self.assertEqual(prior, guided)
        self.assertEqual(fn.call_args.args[-3].argmax(), 4)
        self.assertEqual(fn.call_args.args[-2].argmax(), 0)

    def test_each_row_at_most_once_and_never_recover_a_missing_reply(self):
        case = {"x": "t"}
        key = cg.infer.key(case)
        run = Mock(return_value={"tokens": [1, 2, 9], "first": 0.03, "elapsed": 0.12})
        with tempfile.TemporaryDirectory() as t:
            folder = Path(t)
            args = [folder, key, case, "stamp", run, [9]]
            for _ in range(2):
                self.assertEqual(cg.submit(*args), run.return_value)
            with self.assertRaises(ValueError):
                cg.submit(*args[:3], "changed", *args[4:])
            out = folder / (key + ".json")
            out.write_text(out.read_text().replace("0.12", "0.15"))
            with self.assertRaises(ValueError):
                cg.submit(*args)
            out.unlink()
            self.assertEqual(cg.submit(*args), {"failure": "interrupted"})
            self.assertEqual(run.call_count, 1)

    def test_invalid_records(self):
        ok = {"tokens": [3, 9], "first": 0.1, "elapsed": 0.15}
        cg.validate(ok, [9])
        for updates in [
            {"tokens": [2]},
            {"tokens": [9, 2, 9]},
            {"tokens": [-1, 9]},
            {"tokens": [True, 9]},
            {"tokens": []},
            {"tokens": [1] * (cg.infer.LIMIT + 1)},
            {"extra": 4},
            {"first": 0.151},
            {"elapsed": float("nan")},
        ]:
            with self.assertRaises(ValueError):
                cg.validate(ok | updates, [9])
        with self.assertRaises(ValueError):
            cg.ledger("capture", float("inf"))
