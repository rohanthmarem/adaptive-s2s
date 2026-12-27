import json
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from reasoning_direct_inputs import build, validate_plan
from reasoning_direct_native import Expired, Link, execute_one, packet
from reasoning_direct_records import Journal, activation, validate_receipt, validate_result
from test_reasoning_direct import ToyVocabulary


def rows():
    return build({("question", "raw"): "I need five. Sorry, I need six."}, ToyVocabulary())


def answer(row):
    direct = row["mode"] == "direct"
    return {
        "index": row["index"], "status": "ok", "text": "Six.",
        "generated": 3 if direct else 15, "speech_count": 2,
        "private_count": 0 if direct else 7, "private_blocks": 0 if direct else 1,
        "prime_s": 0.2, "prefill_s": 0.1, "total_s": 0.6,
    }


class MatchedRequests(unittest.TestCase):
    def test_schedule_uses_same_input_and_limited_prefix_control(self):
        data = {
            ("q", "raw"): "three o'clock", ("q", "script"): "3 o'clock",
            ("q", "prefix"): "three",
        }
        planned = build(data, ToyVocabulary())
        self.assertEqual(len(planned), 12)
        self.assertEqual({r["arm"] for r in planned if r["view"] == "prefix"}, {"brief", "native"})
        self.assertEqual(len({r["key"] for r in planned}), 12)
        self.assertEqual(len({r["text_sha256"] for r in planned if r["view"] == "raw"}), 1)
        with self.assertRaises(ValueError):
            validate_plan(planned[:-1], data)
        with self.assertRaises(ValueError):
            validate_plan(list(reversed(planned)), data)
        pair = next(r for r in planned if r["arm"] == "native")
        pair["ids"][0] += 1
        with self.assertRaises(ValueError):
            validate_plan(planned, data)

    def test_modes_and_native_packet_format(self):
        for row in rows():
            index, direct, prefix, size, *ids = map(int, packet(row).split())
            self.assertEqual(index, row["index"])
            self.assertEqual(direct, int(row["arm"] != "native"))
            self.assertEqual(size, len(ids))
            self.assertEqual(ids[prefix-2:prefix], [200000, 200004])
            self.assertEqual(ids[-1-2*direct], 200010)

    def test_all_empty_and_overflow_trials_retained(self):
        data = {("a", "raw"): "", ("b", "raw"): "long text " * 500}
        plan = build(data, ToyVocabulary())
        self.assertEqual(len(plan), 10)
        self.assertEqual({r["status"] for r in plan}, {"empty", "too_long"})
        self.assertTrue(all(not r["ids"] for r in plan))


class NativeContract(unittest.TestCase):
    def test_inconsistent_private_and_speech_counts_fail_closed(self):
        for row in rows():
            result = answer(row)
            validate_result(result, row)
            for bad in (
                {"private_ids": []}, {"private_text": ""}, {"speech_count": 4}, {"status": "capped"},
                {"text": "untrusted <|"}, {"prime_s": float("nan")}, {"total_s": 16.01},
                {"index": -1}, {"private_count": True}, {"generated": 193},
            ):
                with self.assertRaises(ValueError):
                    validate_result(result | bad, row)

    def test_unfinished_record_has_no_visible_text(self):
        row = next(r for r in rows() if r["arm"] == "native")
        result = answer(row) | {"status": "capped", "generated": 192, "text": ""}
        validate_result(result, row)
        with self.assertRaises(ValueError):
            validate_result(result | {"text": "Six."}, row)
        with self.assertRaises(ValueError):
            validate_receipt({"status": "timeout", "wall_s": 16, "result": result}, row)

    def test_fifo_uses_readiness_byte_and_one_complete_reply(self):
        row = rows()[0]
        with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(max_workers=1) as executor, ExitStack() as stack:
            link = Link(stack, folder)

            def synthetic_process():
                with link.source.open("rb") as source, link.target.open("wb") as target:
                    self.assertEqual(source.readline(), b"\n")
                    self.assertEqual(source.readline(), packet(row))
                    target.write(json.dumps(answer(row)).encode() + b"\n")

            done = executor.submit(synthetic_process)
            link.startup(lambda: None, 2)
            response, _ = link.exchange(row, lambda: None)
            self.assertEqual(response, answer(row))
            done.result(timeout=2)

    def test_exact_activation_thresholds(self):
        def outcome(i):
            return {"arm": "native", "view": "raw", "status": "ok", "result": {"private_count": int(i < 2)}}

        records = [outcome(i) for i in range(8)]
        self.assertTrue(activation(records)["passed"])
        self.assertFalse(activation(records[:-1])["passed"])
        self.assertFalse(activation(records[1:] + [outcome(8)])["passed"])
        for index in range(3):
            records[-1-index] = {"arm": "native", "status": "timeout", "view": "raw"}
        self.assertFalse(activation(records)["passed"])


class Resume(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.plan = rows()
        self.journal = Journal(self.folder, "context", self.plan)

    def test_restart_after_partial_request_never_rerolls(self):
        journal = self.journal
        journal.start(0)
        with self.assertRaises(ValueError):
            journal.replay()
        recovered = journal.replay(recover=True)
        self.assertEqual(recovered[0]["status"], "interrupted")
        self.assertEqual(journal.replay(), recovered)
        with self.assertRaises(ValueError):
            journal.start(0)
        with self.assertRaises(ValueError):
            Journal(self.folder, "changed", self.plan).replay()

    def test_reject_gaps_corruption_and_stale_inputs(self):
        journal = self.journal
        journal.start(1)
        with self.assertRaises(ValueError):
            journal.replay(recover=True)
        journal.start(0)
        journal.finish(0, "ok", 1.0, answer(self.plan[0]))
        journal.finish(1, "ok", 1.0, answer(self.plan[1]))
        self.assertEqual(len(journal.replay()), 2)
        other = [self.plan[0] | {"prefix": 1}, *self.plan[1:]]
        with self.assertRaises(ValueError):
            Journal(self.folder, "context", other).replay()
        target = journal.paths(0)[1]
        target.write_text(target.read_text().replace("Six.", "Five."))
        with self.assertRaises(ValueError):
            journal.replay()

    def test_timeout_is_charged_and_requires_new_process(self):
        link = Mock()
        link.exchange.side_effect = Expired()
        self.assertFalse(execute_one(self.journal, self.plan[0], link, lambda: None))
        self.assertEqual(self.journal.replay(), [{"wall_s": 16, "status": "timeout", "result": None}])

    def test_unavailable_does_not_send(self):
        plan = build({("q", "raw"): " "}, ToyVocabulary())
        link = Mock()
        journal = Journal(self.folder, "context", plan)
        self.assertTrue(execute_one(journal, plan[0], link, lambda: None))
        link.exchange.assert_not_called()
        self.assertEqual(journal.replay()[0]["status"], "empty")
