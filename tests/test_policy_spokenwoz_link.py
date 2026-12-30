import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import policy_spokenwoz_data as p87
from scripts import policy_spokenwoz_link as run
from scripts import policy_spokenwoz_link_audit as audit


def synthetic(intro="I need a table", answer="North", other="Thai", question="Which area?"):
    def agent(text, field=None, area="", food=""):
        return {
            "speaker": "Agent", "text": text,
            "metadata": {"restaurant": {"semi": {"area": area, "food": food}}},
            "dialog_act": {"Restaurant-Request": [[field, "?"]]} if field else {},
        }

    def user(text, field=None):
        return {
            "speaker": "User", "text": text, "metadata": {},
            "dialog_act": {"Restaurant-Inform": [[field, text]]} if field else {},
        }

    return {"log": [
        user(intro), agent(question, "Area"), user(answer, "Area"),
        agent("What food?", "Food", answer), user(other, "Food"), agent("Thanks", None, answer, other),
    ]}


def packets(record):
    rows = []
    p87.survey([record], lambda call, turns, win: rows.append((win.kind, audit.cells(win))))
    return rows


class StreamTests(unittest.TestCase):
    def test_json_stream_respects_every_boundary(self):
        raw = ' \n{"A": {"log":[{"text":"nested } \\" ü"}]}, "b.json": {"log":[]}}\t'
        expected = [("a", {"log": [{"text": 'nested } " ü'}]}), ("b", {"log": []})]
        for size in (1, 2, 7, 13, 4096):
            self.assertEqual(list(audit.dialogues(io.StringIO(raw), 2, size)), expected)

    def test_reject_aliases_partial_and_invalid_json(self):
        for raw in (
            '{"A":{}," a.JSON ":{}}', '{"a":{},"a":{}}', '{"a":{},"b":{"x":1,"x":2}}',
            '{"a":{},"b":{},}', '{"a":{},"b":{}} {}', '{"a":{},"b":', '[{},{}]',
            '{"a":{},"b":{"num":NaN}}', '{"a":{},"b":[]}', '{"a":{}}', '{"../a":{},"b":{}}',
        ):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                list(audit.dialogues(io.StringIO(raw), 2, 3))

    def test_manifest_is_plain_lines_bound_to_git_blob(self):
        raw = b"a.json\nB"
        expected = hashlib.sha1(b"blob 8\0" + raw).hexdigest()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp).resolve() / "valListFile.json"
            path.write_bytes(raw)
            self.assertEqual(audit.validation(path, 8, expected, 2), {"a", "b"})
            with self.assertRaises(ValueError):
                audit.validation(path, 8, "9" * 40, 2)
            with self.assertRaises(ValueError):
                audit.validation(path, 8, expected, 1)
            path.write_bytes(b"X.json\nx")
            with self.assertRaises(ValueError):
                audit.validation(path, 8, hashlib.sha1(b"blob 8\0X.json\nx").hexdigest(), 2)

    def test_digest_verified_before_decoding_and_without_extraction(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp).resolve() / "blob"
            raw = b'{"C":{}}'
            path.write_bytes(raw)
            self.assertEqual(list(audit.stream(path, len(raw), p87.digest(raw), 1)), [("c", {})])
            with patch.object(audit, "dialogues") as decoder, self.assertRaises(ValueError):
                list(audit.stream(path, len(raw), "0" * 64, 1))
            decoder.assert_not_called()
            link = path.with_name("alias")
            link.symlink_to(path)
            with self.assertRaises(ValueError):
                list(audit.stream(link, len(raw), p87.digest(raw), 1))


class AuditTests(unittest.TestCase):
    def test_only_completed_pairs_enter_a_prefix_no_later_response_or_key(self):
        record = synthetic(intro="Dinner at 17", answer="South", other="Korean")
        cases = packets(record)
        quartet = next(c for name, c in cases if name == "quartet")
        pair = cases[0][1]
        self.assertEqual(pair[0].memory, ((None, "Dinner at 0"),))
        self.assertEqual(pair[1], quartet[0])
        self.assertEqual(quartet[0].memory, quartet[1].memory)
        self.assertEqual(quartet[1].memory, ((None, "Dinner at 0"), ("Which area?", "South")))
        self.assertEqual(quartet[1].query, "What food?")
        self.assertEqual(quartet[2].memory, (*quartet[0].memory, ("What food?", "Korean")))
        self.assertEqual(quartet[2].memory, quartet[3].memory)
        self.assertEqual(quartet[2].prompt, p87.Prompt("Dinner at 0\nSouth\nKorean", "Which area?"))
        self.assertEqual(set(json.loads(quartet[2].encoded())), {"memory", "query"})
        self.assertNotIn("Korean", quartet[1].encoded().decode())
        self.assertNotIn("What food", quartet[0].encoded().decode())
        record["log"][4]["text"] = "French"
        self.assertEqual(packets(record)[1][1][:2], quartet[:2])

    def test_equivalent_masked_histories_ignore_the_question_and_preserve_sentence_boundaries(self):
        first = audit.Cell(((None, "I need 0 rooms"), ("How long?", "Monday")), "For how long?")
        second = audit.Cell(((None, "i need 0 rooms"), ("What?", "Monday")), "When?")
        third = audit.Cell(((None, "I need"), ("What?", "0 rooms Monday")), "When?")
        self.assertEqual(first.history_key(), second.history_key())
        self.assertNotEqual(first.history_key(), third.history_key())
        self.assertNotEqual(first.key(), second.key())
        self.assertFalse(audit.unseen((second, third), {first.history_key()}))
        self.assertTrue(audit.unseen((third,), {first.history_key()}))

    def test_packet_reader_checks_shape_masking_uniqueness_and_order(self):
        cells = sorted({c for _, group in packets(synthetic()) for c in group}, key=audit.Cell.key)
        raw = b"".join(c.encoded() for c in cells)
        self.assertEqual(audit.unpack(raw), tuple(cells))
        for changed in (
            raw + raw, raw[:-1], b"".join(c.encoded() for c in cells[::-1]),
            p87.canonical({"memory": [[None, "raw 22"]], "query": "How?"}),
            p87.canonical({"memory": [[None, "ok"]], "query": "Where?", "id": "unused"}),
            p87.canonical({"memory": [["Later?", "earlier"]], "query": "Where?"}),
            p87.canonical({"memory": [[None, "ok"], [None, "again"]], "query": "Where?"}),
        ):
            with self.assertRaises(ValueError):
                audit.unpack(changed)

    def test_remove_dev_and_reproduce_blind_P87_window_and_input_seals(self):
        train = [("first", synthetic("Dinner for 4")), ("dev", {"log": "never parsed"})]
        held = [("second", synthetic("A late supper", "South", "Vegan"))]
        summary, populations = audit.compare(train, held, {"dev"})
        fixed, prompts = p87.survey([held[0][1]])
        self.assertEqual(summary["held"]["survey"], fixed)
        self.assertEqual(summary["held"]["inputs_sha256"], p87.digest(b"".join(p.encoded() for p in prompts)))
        self.assertEqual(summary["train"]["survey"]["counts"]["dialogs"], 1)
        self.assertEqual(summary["unseen"]["quartet"], 1)
        self.assertNotIn("Vegan", json.dumps(summary))
        self.assertNotIn("A late supper", json.dumps(summary))
        self.assertFalse(set(populations["train"]) & set(populations["held"]))
        held[0][1]["log"][2]["dialog_act"] = {}
        held[0][1]["log"][5]["metadata"] = {"private": {}}
        self.assertEqual(audit.compare(train, held, {"dev"}), (summary, populations))

    def test_ID_full_call_and_caller_only_leakage_block_membership(self):
        train = [("first", synthetic()), ("dev", {})]
        for held in (
            [("first", synthetic("Another"))], [("dev", synthetic("Other"))],
            [("copy", synthetic())], [("copy", synthetic(question="Another question"))],
            [("copy", synthetic(intro="I NEED   a table."))],
        ):
            with self.assertRaises(ValueError):
                audit.compare(train, held, {"dev"})
        with self.assertRaises(ValueError):
            audit.compare(train[:1], [("held", synthetic("Dinner"))], {"unknown"})

    def test_near_duplicate_flag_is_not_a_training_filter(self):
        long_text = " ".join("unit" + chr(97 + i // 26) + chr(97 + i % 26) for i in range(155))
        train = [("a", synthetic(long_text))]
        held = [("b", synthetic(long_text + " today"))]
        summary, populations = audit.compare(train, held, set())
        self.assertEqual(summary["overlap"]["near_pairs"], 1)
        self.assertTrue(populations["train"] and populations["held"])


class GuardTests(unittest.TestCase):
    def test_window_and_pressure_checks(self):
        for second in ((1, 101, 7), (1, 100, 8), (2, 100, 7)):
            guard = run.Budget(30, sample=lambda: (1, 100, 7))
            guard.check(force=True)
            guard.sample = lambda: second
            with self.assertRaises(RuntimeError):
                guard.check(force=True)
        budget = run.Budget(30, sample=lambda: (1, 100, 7))
        budget.check(force=True)
        budget.sample = lambda: (1, 90, 7)
        budget.check(force=True)
        budget.sample = lambda: (1, 91, 7)
        with self.assertRaises(RuntimeError):
            budget.check(force=True)
        with self.assertRaises(ValueError):
            run.Budget(901, sample=lambda: (1, 100, 7))
        budget = run.Budget(30, sample=lambda: (1, 100, 7))
        budget.prior = 3600
        with self.assertRaises(TimeoutError):
            budget.check()
        with patch.object(run.p87, "peak", return_value=2147483649), self.assertRaises(MemoryError):
            run.Budget(30, sample=lambda: (1, 100, 7)).check()

    def test_charge_only_sealed_cost_or_full_unfinished_reservation(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp).resolve()
            clock = run.Budget(40, sample=lambda: (1, 100, 7))
            first = run.begin(directory, "a" * 64, clock)
            self.assertEqual(clock.prior, 0)
            self.assertTrue(first.is_file())
            second = run.begin(directory, "a" * 64, clock)
            self.assertEqual(clock.prior, 40)
            cost = clock.check(force=True)
            run.finish(second, cost)
            following = run.Budget(40, sample=lambda: (1, 100, 7))
            run.begin(directory, "a" * 64, following)
            self.assertAlmostEqual(following.prior, 40 + cost["seconds"])
            with self.assertRaises(ValueError):
                run.begin(directory, "b" * 64, run.Budget(40, sample=lambda: (1, 100, 7)))
