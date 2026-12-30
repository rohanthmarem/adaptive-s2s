import copy
import hashlib
import struct
import unittest
from collections import Counter
from dataclasses import replace
from threading import Thread

from scripts import v6_cue_prefill as cue


def prompt():
    return cue.Prompt(object(), 2, 7, 32000, 32512, b"a" * 32, b"b" * 32, (248045, 32, 17, 248046, 18))


class Decoder:
    def __init__(self):
        self.calls = []
        self.on_prepare = self.on_decode = lambda: None

    def prepare(self, ids, active):
        self.calls.append(("lower", ids))
        self.on_prepare()
        if active():
            return ("cache", ids)

    def decode(self, ids, code, state, limit, active):
        self.calls.append(("decode", ids, code, state, limit))
        self.on_decode()
        return (code, ids, state) if active() else None


class TurnTests(unittest.TestCase):
    def setUp(self):
        self.decoder = Decoder()
        self.key = prompt()
        self.valid = True
        self.turn = cue.Turn(self.decoder, self.key, lambda: self.valid)

    def test_only_final_cue_drives_decoding_and_consumption_is_single_use(self):
        self.assertTrue(self.turn.prepare())
        self.assertEqual(self.decoder.calls, [("lower", self.key.ids)])
        route, data = self.turn.finish(self.key, 3)
        self.assertEqual((route, data), ("resume", (3, self.key.ids, ("cache", self.key.ids))))
        self.assertEqual(self.decoder.calls[-1][-1], 192)
        with self.assertRaises(RuntimeError):
            self.turn.finish(self.key, 2)
        with self.assertRaises(RuntimeError):
            self.turn.prepare()
        self.assertEqual(len(self.decoder.calls), 2)

    def test_revised_prompt_and_aba_revision_forbid_partial_reuse(self):
        for changes in (
            dict(ids=(248045, 16, 17, 248046, 18)),
            dict(ids=self.key.ids[:-1]), dict(ids=self.key.ids + (9,)),
            dict(revision=9), dict(voice_end=32001), dict(covered=33024),
            dict(text=b"c" * 32), dict(pcm=b"d" * 32),
        ):
            with self.subTest(fields=changes):
                key = replace(self.key, **changes)
                turn = cue.Turn(self.decoder, self.key, lambda: True)
                turn.prepare()
                self.assertEqual(turn.finish(key, 1), ("fresh", (1, key.ids, None)))

    def test_fallback_replays_even_for_identical_ids(self):
        self.turn.prepare()
        self.assertEqual(self.turn.finish(self.key, 0, origin="fallback"), ("fresh", (0, self.key.ids, None)))

    def test_native_without_offer(self):
        self.assertEqual(self.turn.finish(self.key, 2), ("native", (2, self.key.ids, None)))
        self.assertEqual(len(self.decoder.calls), 1)

    def test_cancelled_stale_declined_or_superseded_turn_never_decodes(self):
        for reason in ("cancel", "stale", "decline", "owner", "epoch"):
            with self.subTest(reason=reason):
                turn = cue.Turn(self.decoder, self.key, lambda: self.valid)
                turn.prepare()
                final = self.key
                if reason == "cancel":
                    turn.cancel()
                    turn.cancel()
                if reason == "stale":
                    self.valid = False
                if reason == "owner":
                    final = replace(final, owner=object())
                if reason == "epoch":
                    final = replace(final, epoch=3)
                origin = "declined" if reason == "decline" else "stream"
                self.assertEqual(turn.finish(final, 2, origin=origin), ("revoked", None))
                self.valid = True
        self.assertEqual(len(self.decoder.calls), 5)
        self.assertTrue(all(name == "lower" for name, _ in self.decoder.calls))

    def test_cancellation_during_prepare_does_not_publish_a_state(self):
        def interrupt():
            worker = Thread(target=self.turn.cancel)
            worker.start()
            worker.join(timeout=1)
            self.assertFalse(worker.is_alive())

        self.decoder.on_prepare = interrupt
        self.assertFalse(self.turn.prepare())
        self.assertEqual(self.turn.finish(self.key, 0), ("revoked", None))
        self.assertEqual(self.decoder.calls, [("lower", self.key.ids)])

    def test_cancel_during_decode_suppresses_output(self):
        self.turn.prepare()
        self.decoder.on_decode = self.turn.cancel
        self.assertEqual(self.turn.finish(self.key, 0), ("revoked", None))

    def test_invalid_final_request_burns_the_state(self):
        for bad in (dict(code=True), dict(code=-1), dict(code=4), dict(code=0, origin="other"),
                    dict(code=2, limit=0), dict(code=2, limit=193)):
            turn = cue.Turn(self.decoder, self.key, lambda: True)
            turn.prepare()
            with self.assertRaises(ValueError):
                turn.finish(self.key, **bad)
            with self.assertRaises(RuntimeError):
                turn.finish(self.key, 0)

    def test_invalid_or_mutable_identity_is_rejected(self):
        for bad in (
            dict(epoch=True), dict(revision=-1), dict(pcm=b""), dict(text=bytearray(32)),
            dict(owner=None), dict(voice_end=32513), dict(covered=480001), dict(ids=[]),
            dict(ids=(1,) * 225), dict(ids=(248320,)), dict(ids=(248044,)),
            dict(ids=(True,)), dict(ids=(248070,)), dict(ids=(248076,)), dict(ids=(248071,)),
        ):
            with self.subTest(fields=bad), self.assertRaises(ValueError):
                replace(self.key, **bad)

    def test_cancel_before_work(self):
        self.turn.cancel()
        self.assertFalse(self.turn.prepare())
        self.assertEqual(self.turn.finish(self.key, 1), ("revoked", None))
        self.assertEqual(self.decoder.calls, [])

    def test_prepare_failure_never_falls_through_to_native(self):
        self.decoder.on_prepare = lambda: (_ for _ in ()).throw(ValueError("corrupt"))
        with self.assertRaisesRegex(ValueError, "corrupt"):
            self.turn.prepare()
        with self.assertRaises(RuntimeError):
            self.turn.finish(self.key, 1)

    def test_worker_ownership_and_fresh_generation(self):
        rejected = []

        def take():
            with self.assertRaises(RuntimeError):
                self.turn.finish(self.key, 1)
            rejected.append(True)

        self.turn.prepare()
        other = Thread(target=take)
        other.start()
        other.join(timeout=1)
        self.assertEqual(rejected, [True])
        self.assertEqual(self.turn.finish(self.key, 1)[0], "resume")


def packet():
    return b"".join(struct.pack("<224q", 248045, i, 248046, *([-1] * 221)) for i in cue.ROWS)


def synthetic():
    records = []
    for case, row, code in cue.cases():
        oracle = {
            "first": 20 + code, "first_logits": "1" * 64, "hybrid": "2" * 64,
            "lower": "3" * 64, "elapsed_ns": 4, "guard_bytes": 16_000_000, "resident_bytes": 32_000_000,
        }
        trials = []
        for repeat in range(3):
            trial = {"order": cue.render_order(case, repeat)}
            for arm in "ABC":
                full = not repeat and arm != "C"
                first = {"A": 80, "B": 54, "C": 90}[arm] * 10**6
                trial[arm] = {
                    "route": "native" if arm == "A" else "resume", "ids": [20 + code] + ([cue.STOPS[0]] if full else []),
                    "reason": "stop" if full else "first", "first_ns": first,
                    "end_ns": first + (10**8 if full else 1), "cpu_ns": 10**6,
                    "prep_ns": 0 if arm == "A" else 36_000_000, "state_length": 4 if full else 3,
                    "hybrid": "4" * 64 if full else oracle["hybrid"], "first_logits": oracle["first_logits"],
                    "trajectory": "5" * 64 if full else oracle["first_logits"],
                    "lower": None if arm == "A" else oracle["lower"],
                }
            trials.append(trial)
        records.append({"row": row, "code": code, "length": 3, "oracle": oracle, "trials": trials})
    revisions = [
        {
            "case": i, "reason": reason,
            "result": records[i]["trials"][0]["A"] | {"route": "fresh", "prep_ns": 46_000_000},
        }
        for i, reason in enumerate(cue.REFUSALS)
    ]
    return {
        "study": "D40", "input_sha": hashlib.sha256(packet()).hexdigest(),
        "budget_s": 900, "wall_ns": 30 * 10**9, "warmup_ns": 10**9,
        "cold_first_ns": 100_000_000,
        "work": {"preparations": 79, "resumptions": 74, "native_prompts": 41, "decisions": 143},
        "records": records, "revisions": revisions,
        "cancellation": {"route": "revoked", "elapsed_ns": 11, "prep_ns": 9, "emitted": 0},
        "summary": cue._summary(records, revisions),
    }


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        self.receipt = synthetic()
        self.cases = self.receipt["records"]

    def reread(self):
        self.receipt["summary"] = cue._summary(self.cases, self.receipt["revisions"])
        return cue.check(self.receipt, packet())

    def test_orders_charge_and_distinct_denominators(self):
        for repeat in range(3):
            counts = Counter(entry["trials"][repeat]["order"] for entry in self.cases)
            self.assertEqual(counts, dict.fromkeys(cue.ORDERS, 2))
        for case in self.cases:
            for arm in "ABC":
                self.assertEqual({t["order"].index(arm) for t in case["trials"]}, {0, 1, 2})
        stats = cue.check(self.receipt, packet())
        self.assertEqual(stats["cases"], 12)
        self.assertEqual(stats["distinct_prompts"], 3)
        self.assertEqual(stats["status"], "candidate_for_opportunity_census")
        self.assertEqual(stats["paired_first_ms"], 26)
        self.assertEqual(stats["charged_first"]["p50_ms"], 90)
        self.assertEqual(stats["charged_return"]["p50_ms"], 190)
        self.assertEqual(stats["revisions"]["wasted_prep_ns"], 184_000_000)

    def test_exact_negative_keeps_all_costs(self):
        observation = self.cases[0]["trials"][0]["B"]
        observation.update(ids=[20, cue.STOPS[1]], hybrid="a" * 64, trajectory="b" * 64)
        result = self.reread()
        self.assertEqual(result["status"], "negative")
        self.assertEqual(result["exact"]["tokens"], 11)
        self.assertEqual(result["exact"]["all_logits"], 11)
        self.assertEqual(result["exact"]["exit_cache"], 11)
        self.assertEqual(result["faster_first"], 12)
        self.assertEqual(result["paired_return_ms"], 26)

    def test_same_ids_and_changed_linear_cache_are_negative(self):
        for trial in self.cases[-1]["trials"]:
            for arm in "BC":
                trial[arm]["lower"] = "8" * 64
        result = self.reread()
        self.assertEqual(result["exact"]["tokens"], 12)
        self.assertEqual(result["exact"]["boundary"], 11)
        self.assertEqual(result["status"], "negative")

    def test_tail_regressions_are_visible_and_median_vetoes(self):
        for case in self.cases[:7]:
            case["trials"][0]["B"]["end_ns"] += 70 * 10**6
        result = self.reread()
        self.assertEqual(result["paired_return_ms"], -44)
        self.assertEqual(result["status"], "negative")
        self.assertEqual(result["return"]["B"]["p95_ms"], 224)

    def test_speed_and_win_cutoffs(self):
        for case in self.cases:
            for trial in case["trials"]:
                trial["B"]["first_ns"] = 60_000_000
                trial["B"]["end_ns"] += 100_000_000 if trial["B"]["reason"] == "first" else 0
        self.assertEqual(self.reread()["status"], "candidate_for_opportunity_census")
        for case in self.cases[:3]:
            for trial in case["trials"]:
                trial["B"]["first_ns"] = 80_000_000
        self.assertEqual(self.reread()["status"], "negative")

    def test_bad_replay_rejected_even_if_summary_recomputed(self):
        for field, value in (
            ("ids", [21]), ("state_length", 4), ("first_logits", "0" * 64), ("hybrid", "6" * 64),
            ("route", "fresh"), ("cpu_ns", False), ("lower", "z" * 64), ("reason", "length"),
            ("prep_ns", 100_000_000), ("end_ns", 1),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                altered = copy.deepcopy(self.receipt)
                altered["records"][0]["trials"][2]["C"][field] = value
                altered["summary"] = cue._summary(altered["records"], altered["revisions"])
                cue.check(altered, packet())

    def test_missing_controls_stale_or_impossible_receipt_rejected(self):
        for change in (
            lambda r: r["summary"].update(status="negative"),
            lambda r: r["cancellation"].update(emitted=1),
            lambda r: r["work"].update(decisions=144),
            lambda r: r["revisions"][0]["result"].update(hybrid="d" * 64),
            lambda r: r["revisions"][0]["result"].update(route="resume"),
            lambda r: r["revisions"].pop(), lambda r: r["records"].pop(),
            lambda r: r["records"][0]["trials"][0].update(order="CBA"),
            lambda r: r["records"][1]["oracle"].update(lower="4" * 64),
            lambda r: r.update(wall_ns=1), lambda r: r.update(wall_ns=901 * 10**9),
            lambda r: r.update(input_sha="a" * 64),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                modified = copy.deepcopy(self.receipt)
                change(modified)
                cue.check(modified, packet())

    def test_terminal_includes_stop_and_blocks_reserved_ids(self):
        for stop in cue.STOPS:
            self.assertEqual(cue.finish_reason([stop], 1), "stop")
        self.assertEqual(cue.finish_reason([248045], 192), "reserved")
        self.assertEqual(cue.finish_reason([6] * 192, 192), "length")
        for tokens in ([], [1], [248046, 1], [248045, 1], [248320], [True]):
            with self.subTest(tokens=tokens), self.assertRaises(ValueError):
                cue.finish_reason(tokens, 192)

    def test_bad_prompt_panel_rejected(self):
        raw = packet()
        for corrupt in (raw[:-8], raw[:1792] * 3, raw[:32] + struct.pack("<q", 3) + raw[40:]):
            with self.assertRaises(ValueError):
                cue.panel(corrupt)
