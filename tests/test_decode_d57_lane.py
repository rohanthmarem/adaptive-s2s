from __future__ import annotations

import threading
from concurrent.futures import Future
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from inkling_duplex.turn_encoder import TurnEncoder
from scripts.decode_d55 import PERIOD, TICK, pin, sha
from scripts.decode_d57.capture import drive
from scripts.decode_d57.lane import Ring, bounded
from scripts.decode_d57.replay import inspect_capture


class Clock:
    def __init__(self):
        self.t = 1000000
        self.lock = threading.Lock()

    def __call__(self):
        with self.lock:
            self.t += 100
            return self.t

    def sleep(self, seconds):
        with self.lock:
            self.t += round(seconds * 10**9)


class Decoder:
    _update_interval = 1.0

    def __init__(self, fixture):
        self.test = fixture
        self._stream = self
        self.offset = self.last = 0

    def update_transcription(self, flags=0):
        line = SimpleNamespace(text=str(self.offset), is_complete=bool(flags))
        return SimpleNamespace(lines=[line])

    def push(self, x):
        case = self.test
        if self.offset == case.hold * TICK:
            case.entered.set()
            if not case.resume.wait(3):
                raise RuntimeError("missing release")
            if case.fail:
                raise case.fail
        case.blocks.append(x.tobytes())
        self.offset += len(x)
        if self.offset - self.last >= 16000:
            self.update_transcription()
            self.last = self.offset

    def finish(self):
        self.test.stops += 1
        self.update_transcription(1)
        words = () if self.test.declined else (("one", 0.0, 0.01),)
        return SimpleNamespace(status="no_path" if self.test.declined else "ok",
                               speech=SimpleNamespace(text="one", words=words))

    def cancel(self):
        self.test.cancelled += 1


class Engine:
    active = runtime = head = None

    def __init__(self, case):
        self.decoder = case.decoder

    def begin(self):
        decoder = self.decoder
        return SimpleNamespace(decoder=decoder, push=decoder.push, cancel=decoder.cancel, finish=decoder.finish)

    def close(self):
        self.decoder = None


class Listener:
    def __init__(self, test):
        self.test = test
        self._last = None

    def push(self, x):
        self.test.heard.append(x.tobytes())
        if len(self.test.heard) == self.test.hold + 1 and not self.test.entered.wait(3):
            raise RuntimeError("missing owner")
        self._last = np.full((1, 8), x[0], dtype="<f4")
        if self.test.slow and len(self.test.heard) == self.test.cap + 1:
            self.test.clock.sleep(0.09)

    def finish(self, tail):
        self.test.heard.append(tail.tobytes())
        return self._last

    def cancel(self):
        self._last = None


class Fixture:
    def __init__(self, arm="listen", *, cap=4, ticks=16, tail=480, refuse=False, fail=None,
                 slow=False, declined=False, clock=None, hold=0):
        self.clock, self.entered, self.resume = clock or Clock(), threading.Event(), threading.Event()
        self.hold = hold
        self.cap, self.fail, self.slow, self.declined = cap, fail, slow, declined
        self.heard, self.blocks, self.waits = [], [], []
        self.cancelled = self.stops = 0
        self.decoder = Decoder(self)
        self.source = TurnEncoder(SimpleNamespace(stream=lambda: Listener(self)))
        n = ticks * TICK + tail
        self.data = np.arange(n, dtype="<f4").tobytes()
        self.row = dict(slot=0, samples=n, arm=arm, start=self.clock(), identity=dict(input=sha(self.data)))
        test = self

        class Bound(bounded(n)):
            def wait_head(self, future, until):
                test.waits.append((len(test.heard), until))
                if refuse and test.entered.is_set():
                    test.clock.sleep(0.09)
                    return False
                if test.entered.is_set():
                    test.resume.set()
                future.result(timeout=3)
                return True

            def _revoke(self):
                super()._revoke()
                test.resume.set()

        self.lane = Bound(lambda: Engine(self), self.row, cap, now=self.clock)

    def run(self):
        try:
            drive(self.source, self.lane, self.data, self.row, lambda: None,
                  wait=self.clock.sleep, code=lambda scores: 1)
        finally:
            self.resume.set()
            self.lane.close()
        inspect_capture(self.row, self.cap)
        return self.row


class RingTests(TestCase):
    def test_separate_bounded_storage_readonly_views(self):
        ring = Ring(4)
        raw = np.arange(TICK, dtype="<f4").tobytes()
        views = [ring.acquire(i, raw) for i in range(5)]
        self.assertEqual(ring.nbytes, 25600)
        self.assertFalse(any(np.shares_memory(x, y) for i, x in enumerate(views) for y in views[:i]))
        for x in views:
            self.assertFalse(x.flags.writeable)
            with self.assertRaises(ValueError):
                x.setflags(write=True)
        with self.assertRaises(ValueError):
            ring.acquire(5, raw)
        ring.release(0)
        final = ring.acquire(5, raw[:1920])
        self.assertEqual((len(final), final.tobytes()), (480, raw[:1920]))
        with self.assertRaises(ValueError):
            ring.get(0)
        with self.assertRaises(ValueError):
            ring.release(0)

    def test_ring_uses_permit_count_plus_one(self):
        self.assertEqual(Ring(1).nbytes, 10240)
        for cap in (0, True, 2, 5):
            with self.assertRaises(ValueError):
                Ring(cap)

    def test_invalid_pcm_or_sequence(self):
        for block in (b"", b"x", bytes(5124), np.array([np.nan], dtype="<f4").tobytes()):
            with self.assertRaises(ValueError):
                Ring(1).acquire(0, block)
        with self.assertRaises(ValueError):
            Ring(1).get(0)


class OrderingTests(TestCase):
    def test_underlying_future_timeout_and_native_timeout_differ(self):
        wait = bounded(TICK).wait_head
        clock = SimpleNamespace(now=lambda: 11)
        future = Future()
        self.assertFalse(wait(clock, future, 10))
        self.assertFalse(wait(clock, future, 12))
        self.assertFalse(future.cancelled())
        future.set_exception(TimeoutError("inside worker"))
        with self.assertRaisesRegex(TimeoutError, "inside worker"):
            wait(clock, future, 100)

    def test_inflight_refresh_after_revocation_is_not_published(self):
        case = Fixture("wait", cap=1, refuse=True, hold=12)
        row = case.run()
        self.assertEqual(len(row["packets"]), 14)
        self.assertEqual(row["lane"]["suppressed"], 1)
        self.assertEqual(row["updates"], [])
        self.assertEqual(case.stops, 0)

    def test_real_owners_same_pcm_different_pressure_order(self):
        for cap in (1, 4):
            rows = []
            for arm, count in (("wait", cap), ("listen", cap + 1)):
                case = Fixture(arm, cap=cap)
                row = case.run()
                rows.append(row)
                self.assertEqual(case.waits[0], (count, row["origin"] + (cap + 2) * PERIOD))
                self.assertEqual((case.stops, case.cancelled), (1, 0))
                self.assertEqual(b"".join(case.blocks), case.data)
                self.assertEqual(b"".join(case.heard), case.data)
                self.assertEqual(row["lane"]["peak_reserved"], cap)
                self.assertEqual(row["lane"]["buffers"], cap + 1)
                self.assertTrue(row["lane"]["separate_thread"])
                self.assertIsNone(case.source._latest)
                self.assertIsNone(case.source._reader)
                self.assertNotIn("update_transcription", vars(case.decoder))
                self.assertEqual([(u["samples"], u["stop"]) for u in row["updates"]],
                                 [(13 * TICK, False), (16 * TICK + 480, True)])
            self.assertEqual(rows[0]["identity"], rows[1]["identity"])
            self.assertEqual(rows[0]["identity"]["aligned_words"], pin((("one", 0.0, 0.01),)))

    def test_stop_and_update_at_distinct_watermarks(self):
        row = Fixture(ticks=26, tail=1).run()
        self.assertEqual([u["samples"] for u in row["updates"]], [16640, 33280, 33281])
        self.assertEqual([u["stop"] for u in row["updates"]], [False, False, True])

    def test_same_watermark_stop_is_separate(self):
        row = Fixture(ticks=12, tail=640).run()
        self.assertEqual([(u["samples"], u["stop"]) for u in row["updates"]], [(16000, False), (16000, True)])

    def test_declined_alignment_never_delivers_a_cue(self):
        row = Fixture(declined=True).run()
        self.assertEqual(row["alignment"], "no_path")
        self.assertIsNone(row["identity"]["hard_code"])
        self.assertTrue(row["lane"]["released"])

    def test_timeout_retires_pending_and_keeps_evidence(self):
        for arm, heard in (("wait", 4), ("listen", 5)):
            case = Fixture(arm, refuse=True)
            row = case.run()
            self.assertEqual(row["outcome"], "refused")
            self.assertEqual(len(case.heard), heard)
            self.assertEqual((case.stops, case.cancelled), (0, 1))
            self.assertEqual(row["lane"]["unretired_at_cancel"], 4)
            self.assertTrue(row["lane"]["joined"] and row["lane"]["released"])
            self.assertEqual(row["lane"]["occupied_after_close"], 0)
            self.assertEqual(len(row["packets"]), 5)
            self.assertNotIn("submit", row["packets"][-1])
            self.assertEqual(row["updates"], [])
            self.assertIsNone(case.source._latest)

    def test_wait_uses_original_deadline_after_slow_listener(self):
        case = Fixture(cap=1, slow=True, refuse=True)
        row = case.run()
        self.assertEqual(row["outcome"], "refused")
        packet = row["packets"][-1]
        self.assertLess(packet["due"] + PERIOD, packet["wait"][0])

    def test_tail_refusal_has_no_early_stop_or_cue(self):
        case = Fixture(ticks=4, tail=480, refuse=True)
        row = case.run()
        self.assertEqual(row["packets"][-1]["samples"], row["samples"])
        self.assertEqual(case.stops, 0)
        self.assertIsNone(case.source._reader)

    def test_failure_is_not_a_regular_refusal(self):
        for error in (RuntimeError("owner"), TimeoutError("native")):
            case = Fixture(fail=error)
            with self.assertRaisesRegex(type(error), str(error)):
                case.run()
            self.assertTrue(case.lane.log["joined"])
            self.assertIsNone(case.source._reader)

    def test_bad_source_hash_cancels_without_final_publication(self):
        case = Fixture()
        case.lane._expected = "0" * 64
        with self.assertRaises(ValueError):
            case.run()
        self.assertEqual(case.stops, 0)
        self.assertTrue(case.lane.log["joined"])
        self.assertIsNone(case.source._reader)

    def test_join_remains_idempotent(self):
        case = Fixture()
        case.run()
        case.lane.close()
        self.assertEqual(case.stops, 1)
        self.assertIsNone(case.source._active)

class ReplayTests(TestCase):
    def test_rejects_retimed_due_and_tail(self):
        row = Fixture().run()
        for index in (0, -1):
            row["packets"][index]["due"] += 1
            with self.assertRaises(ValueError):
                inspect_capture(row, 4)
            row["packets"][index]["due"] -= 1

    def test_no_false_deadline_before_publication_or_listener(self):
        for field in ("ready", "listener", "front", "retired", "check"):
            row = Fixture().run()
            row["packets"][0][field] = row["origin"]
            with self.assertRaises(ValueError):
                inspect_capture(row, 4)

    def test_no_covert_or_skipped_slots(self):
        for field, value in (("slot", 3), ("depth", 0), ("pcm", "abc"), ("samples", 0)):
            row = Fixture().run()
            row["packets"][4][field] = value
            with self.assertRaises(ValueError):
                inspect_capture(row, 4)

    def test_rejects_unjoined_or_outstanding_work(self):
        for field in ("joined", "released", "separate_thread"):
            row = Fixture().run()
            row["lane"][field] = False
            with self.assertRaises(ValueError):
                inspect_capture(row, 4)

    def test_stop_never_substitutes_a_partial(self):
        row = Fixture().run()
        row["updates"][0]["stop"] = True
        with self.assertRaises(ValueError):
            inspect_capture(row, 4)

    def test_wrong_completion_flags_or_watermarks(self):
        for field, value in (("samples", TICK), ("sequence", 0), ("lines", [["e" * 64, True]])):
            row = Fixture().run()
            row["updates"][0][field] = value
            with self.assertRaises(ValueError):
                inspect_capture(row, 4)

    def test_unreported_failed_ingress_rejected(self):
        row = Fixture(refuse=True).run()
        row["packets"].pop()
        with self.assertRaises(ValueError):
            inspect_capture(row, 4)

    def test_incomplete_coverage_never_accepted(self):
        row = Fixture().run()
        row["packets"].pop()
        with self.assertRaises(ValueError):
            inspect_capture(row, 4)

    def test_premature_wait_or_late_rebase_is_corrupt(self):
        row = Fixture().run()
        row["packets"][4]["wait"][1] = row["packets"][4]["due"] + PERIOD + 1
        with self.assertRaises(ValueError):
            inspect_capture(row, 4)


class JournalTests(TestCase):
    def trial(self, root, stage, clips):
        from scripts.decode_d55.receipts import Journal
        from scripts.decode_d57 import CAPACITIES, ORDER, protocol
        from scripts.decode_d57.pace import source
        from scripts.decode_d57.replay import replay
        from scripts.decode_d57.score import compare

        cap = CAPACITIES[stage]
        contents = [np.arange(n, dtype="<f4").tobytes() for n in protocol()["input"]["samples"]]
        sources = [source(r, data) for r, data in zip(clips, contents, strict=True)]
        plan = pin("synthetic")
        journal = Journal(root, stage, plan, pin(sources))
        point = dict(pressure=1, rss=50, physical=40, peak_rss=55, peak_physical=66,
                     cleared=dict(active_bytes=20, peak_active_bytes=40, cache_bytes=0))
        clock = Clock()
        memory = dict.fromkeys(("registered", "listener_loaded", "language_loaded", "before_turns", "released"), point)
        report = dict(memory=memory, order=list(map(list, ORDER)), inputs=sources, permits=cap,
                      released_leases=0, decode=dict(loader=dict(after_clear=dict(cache_bytes=0, active_bytes=0))),
                      setup_wall_ns=20, prepared=30, admitted=10, setup_cpu_ns=10, cpu=250,
                      listener_setup_ns=2, input_read_ns=3, voice_warm_ns=4)
        for slot, arm in ORDER:
            journal.start(slot, arm)
            ticks, tail = divmod(sources[slot]["samples"], TICK)
            case = Fixture(arm, cap=cap, ticks=ticks, tail=tail, refuse=(slot == 1 and arm == "listen"), clock=clock)
            case.row["slot"] = slot
            row = case.run()
            if row["outcome"] == "complete":
                row["identity"]["status"] = "invalid_prompt"
            for k in protocol()["parity"]["identity"]:
                row["identity"].setdefault(k, None)
            row.update(memory=dict.fromkeys(("asr_loaded", "asr_closed", "after_turn"), point),
                       draft=dict(streams=[]), leases=0, reply=dict(frames=[], releases=[], request=None,
                       work=[], steps=[], prefix=[]), end=clock(), settled=clock(), cpu=10, foreground_cpu=1,
                       capture_cpu=5, asr_setup=2, retained=0)
            journal.finish(row)
        report.update(ended=clock(), head=journal.head)
        turns = replay(report, stage, root, plan)
        aggregate = compare(turns, stage)
        self.assertFalse(aggregate["decision"]["qualified"])
        self.assertEqual(aggregate["matched_declines"], 3)
        candidate = aggregate["arms"]["listen"]
        self.assertEqual(candidate["refusals"], 1)
        self.assertEqual(candidate["scheduled_packets"], 396)
        self.assertEqual(candidate["lanes"]["joint"]["deadlines"], 392)
        self.assertGreater(candidate["lanes"]["joint"]["unfinished"], 0)
        self.assertEqual(aggregate["arms"]["wait"]["stop_calls"], 4)
        self.assertEqual(aggregate["arms"]["wait"]["partial_calls"], 28)
        self.assertNotIn(sources[0]["input"], str(aggregate))
        self.assertNotIn("updates", aggregate)
        with (root / "event-01.json").open("ab") as handle:
            handle.write(b" ")
        with self.assertRaises(ValueError):
            replay(report, stage, root, plan)
        return aggregate

    def test_refused_and_unreached_in_each_independent_replay(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from scripts.decode_d57 import protocol

        clips = [dict(id=pin(i), pcm=pin(-i), start=0, stop=n)
                 for i, n in enumerate(protocol()["input"]["samples"])]
        with patch("scripts.decode_d57.cohort", return_value=clips):
            for stage in ("primary", "stress"):
                with TemporaryDirectory() as home:
                    aggregate = self.trial(Path(home).resolve(), stage, clips)
                    self.assertEqual(aggregate["permits"], 4 if stage == "primary" else 1)

    def test_export_replay_rejects_drift(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from scripts.decode_d57 import audit

        proof = {"primary": {"decision": {"outcome": "veto"}}}
        report = dict(phase="export", plan_sha256=pin(0))
        with TemporaryDirectory() as home, patch.object(audit, "result", return_value=proof), \
                patch.object(audit, "RESULT", Path(home).resolve() / "result.json"):
            audit.collect({}, report)
            history = dict(export=(report.copy(), {}))
            report["phase"] = "verify"
            audit.collect(history, report)
            self.assertEqual(report["decision"], "veto")
            with audit.RESULT.open("ab") as handle:
                handle.write(b" ")
            with self.assertRaises(ValueError):
                audit.collect(history, report)
