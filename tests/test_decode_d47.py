import sys
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from inkling_duplex.sentence_preview import OnsetSession
from inkling_duplex.turn_encoder import TurnEncoder
from scripts import decode_d45_results as audit
from scripts import decode_d47 as run
from scripts import decode_d47_clock as clock
from scripts.reasoning_audio_repair.common import encoded, pin, sha
from scripts.v6_tone_generate import TokenStream
from tests import test_decode_d45 as fake


PAYLOAD = np.linspace(-0.5, 0.5, clock.SAMPLES, dtype="<f4").tobytes()
EXPECTED = fake.APPROVED | {"input_pcm_sha256": sha(PAYLOAD), "input_samples": clock.SAMPLES}
CONTRACT = SimpleNamespace(baseline={k: EXPECTED[k] for k in run.d45.REQUEST + run.d45.AUDIO},
                           signature=pin(EXPECTED))


class Input:
    def __init__(self, first=0):
        self.time = 37
        self.first = first
        self.asr = []
        self.listener = []
        self.closed = False
        self.active = None
        self.decoder = self.runtime = self.head = object()
        self.status = "ok"
        self.source = TurnEncoder(SimpleNamespace(stream=self.stream))
        self.source.take = Mock(side_effect=AssertionError("Replayed input"))

    def wait(self, seconds):
        if not 0 < seconds <= 0.08:
            raise AssertionError("Expected one bounded arrival interval")
        self.time += round(seconds * 1e9)

    def begin(self):
        self.active = self
        return self

    def push(self, block):
        self.asr.append((self.time, block))
        self.time += self.first if len(self.asr) == 1 else 2_000_000

    def stream(self):
        def advance(block):
            self.listener.append(block)
            self.time += 1_000_000
            return fake.LOGITS.copy()

        return SimpleNamespace(push=advance, finish=advance)

    def finish(self):
        self.time += 9_000_000
        self.active = None
        return SimpleNamespace(status=self.status, speech=SimpleNamespace(text=fake.TRANSCRIPT))

    def close(self):
        self.active = self.decoder = self.runtime = self.head = None
        self.time += 4_000_000
        self.closed = True

    def read(self, trace, data=PAYLOAD):
        return clock.capture(self.source, self, data, sha(PAYLOAD), trace, lambda: self.time, self.wait)


class Capture(unittest.TestCase):
    def test_paced_visible_prefix_and_exact_residual(self):
        reader, trace = Input(), {}
        origin, text = reader.read(trace)
        self.assertEqual(text, fake.TRANSCRIPT)
        self.assertEqual([t - origin for t, _ in reader.asr], list(clock.ARRIVALS))
        self.assertEqual(clock.ARRIVALS[-1], 4_980_000_000)
        self.assertEqual([len(block) for block in reader.listener], [1280] * 62 + [320])
        for _, block in reader.asr:
            self.assertEqual(len(block.base), block.nbytes)
            self.assertFalse(block.flags.writeable)
        self.assertEqual(b"".join(block.tobytes() for block in reader.listener), PAYLOAD)
        self.assertEqual(b"".join(block.tobytes() for _, block in reader.asr), PAYLOAD)
        self.assertEqual(trace["cue"]["code"], 2)
        self.assertEqual(trace["cue"]["speech_sha256"], EXPECTED["speech_sha256"])
        self.assertIsNone(reader.source._latest)
        reader.source.take.assert_not_called()
        self.assertTrue(reader.closed and trace["asr_closed"])
        self.assertNotIn(fake.TRANSCRIPT.encode(), encoded(trace))
        costs = clock.pacing(trace)["ns"]
        self.assertEqual(costs["max_lateness"], 0)
        self.assertEqual(costs["asr_push"], 62 * 2_000_000)
        self.assertEqual(costs["listener_and_dispatch"], 62_000_000)
        self.assertEqual(costs["end_to_recognition"], 11_000_000)
        self.assertEqual(costs["cue"], 1_000_000)
        self.assertEqual(costs["close"], 4_000_000)

    def test_overruns_catch_up_without_advancing_the_clock_or_dropping_audio(self):
        reader, trace = Input(first=205_000_000), {}
        reader.read(trace)
        costs = clock.pacing(trace)
        self.assertEqual(costs["max_queued_behind_current"], 1)
        self.assertEqual(costs["max_pending_after_push"], 2)
        self.assertEqual(costs["over_80ms"], 1)
        self.assertEqual(costs["late_starts_over_80ms"], 1)
        self.assertEqual(costs["ns"]["max_lateness"], 126_000_000)
        self.assertEqual(costs["ns"]["final_lateness"], 0)
        self.assertEqual(len(reader.asr), 63)
        self.assertEqual(trace["blocks"][3][0], 320_000_000)

    def test_tampered_clock_or_missing_tail_is_rejected(self):
        trace = {}
        Input().read(trace)
        for i, value in ((0, clock.ARRIVALS[0] - 1), (1, 0), (2, 80_000_000)):
            altered = deepcopy(trace)
            altered["blocks"][0][i] = value
            with self.assertRaisesRegex(ValueError, "arrival_order"):
                clock.pacing(altered)
        trace["blocks"].pop()
        with self.assertRaisesRegex(ValueError, "block_count"):
            clock.pacing(trace)

    def test_never_falls_back_after_bad_asr_changed_input_or_aborted_capture(self):
        for data, status, reason in (
            (PAYLOAD, "text_only", "unusable_asr"), (PAYLOAD[:-4], "ok", "input_extent"),
            (PAYLOAD[:-4] + bytes(4), "ok", "stale_listener"),
        ):
            reader = Input()
            reader.status = status
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                reader.read({}, data)
            self.assertTrue(reader.closed)
            self.assertIsNone(reader.source._reader)
            reader.source.take.assert_not_called()
        reader = Input()
        reader.push = Mock(side_effect=RuntimeError("Interrupted input"))
        with self.assertRaisesRegex(RuntimeError, "Interrupted"):
            reader.read({})
        self.assertTrue(reader.closed)
        self.assertIsNone(reader.source._active)

    def test_close_must_release_the_entire_asr(self):
        reader = Input()
        reader.close = Mock()
        with self.assertRaisesRegex(ValueError, "asr_not_closed"):
            reader.read({})
        reader.close.assert_called_once()


class Generator(fake.Generator):
    def events(self):
        for event in super().events():
            yield replace(event, elapsed_s=5e-9, active_s=4e-9, setup_s=1e-9)


def request(session, index):
    trace = {"index": index, "mode": run.d45.ORDER[index], "asr_setup_ns": 8, "setup_to_capture_ns": 10}
    reader = Input()
    session.agent.source = reader.source
    _, text = reader.read(trace)
    session.agent.render = Mock(return_value=fake.PROMPT)
    outcome = run.measure(session, text, trace, perf_counter_ns() - trace["closed_ns"])
    trace["turn_cpu_ns"] = trace["capture_cpu_ns"] + trace["delivery"]["cpu_ns"]
    session.agent.render.assert_called_once_with(
        system_prompt=None, history=[], user_text=text.strip(), num_audio_tokens=0
    )
    return trace, outcome


class Delivery(unittest.TestCase):
    def test_every_arm_has_independent_pcm_and_three_distinct_time_origins(self):
        generator, voice = Generator(), fake.Voice()
        traces = []
        with TemporaryDirectory() as tmp, OnsetSession(generator, fake.Vocabulary(), voice) as session:
            folder = Path(tmp).resolve(strict=True)
            session.agent = fake.agent(generator)
            for index, mode in enumerate(run.d45.ORDER):
                trace, outcome = request(session, index)
                signature = run.verify_delivery(trace, *outcome, CONTRACT)
                self.assertEqual(signature, EXPECTED)
                run.save_wave(folder, trace, signature, outcome[-1])
                raw = (folder / f"{index}-{mode}.wav").read_bytes()
                self.assertEqual(trace["wave_sha256"], sha(raw))
                self.assertEqual(audit.audio(raw, EXPECTED).tobytes(), fake.PCM.tobytes())
                self.assertEqual(len(trace["delivery"]["work"]), 1 if mode == "whole" else 2)
                traces.append(trace)
        self.assertEqual(generator.closed, 7)
        self.assertNotIn(fake.ANSWER.encode(), encoded(traces))
        self.assertNotIn(fake.TRANSCRIPT.encode(), encoded(traces))
        summary = run.summarize(traces, EXPECTED)
        self.assertEqual(summary["first"]["index"], 0)
        self.assertEqual([r["index"] for r in summary["warm"]], list(range(1, 7)))
        times = [r["ns"] for r in [summary["first"], *summary["warm"]]]
        for item in times:
            self.assertEqual(item["capture_to_ready"] - item["end_to_ready"], 4_980_000_000)
            self.assertEqual(item["end_to_ready"] - item["recognition_to_ready"], 11_000_000)
            self.assertGreaterEqual(item["decision_to_ready"], 0)
        for pair, (a, b, c) in zip(summary["paired"], ((1, 2, 3), (6, 5, 4)), strict=True):
            for key in ("end_to_ready", "request_to_ready"):
                self.assertEqual(pair["split_minus_whole_ns"][key], times[b][key] - times[a][key])
                self.assertEqual(pair["preview_minus_split_ns"][key], times[c][key] - times[b][key])
        with self.assertRaises(ValueError):
            run.summarize(traces[:-1], EXPECTED)
        traces[5]["index"] = 6
        with self.assertRaises(ValueError):
            run.summarize(traces, EXPECTED)

    def test_private_prefix_before_stop_and_reference_only_after_completion(self):
        voice = fake.Voice()
        generator = Generator(before_stop=lambda: self.assertTrue(voice.ready.wait(2)))
        with OnsetSession(generator, fake.Vocabulary(), voice) as session:
            session.agent = fake.agent(generator)
            trace, outcome = request(session, 3)
        row = trace["delivery"]
        self.assertLess(row["work"][0]["end_ns"], row["decision_ns"])
        self.assertGreaterEqual(row["audio"]["release_ns"][0], row["decision_ns"])
        wrong = SimpleNamespace(baseline=CONTRACT.baseline, signature="0" * 64)
        with self.assertRaisesRegex(ValueError, "unapproved_response"):
            run.verify_delivery(trace, *outcome, wrong)
        self.assertEqual(generator.closed, 1)

    def test_pcm_drift_unreleased_asr_and_forged_split_do_not_pass(self):
        generator = Generator()
        with OnsetSession(generator, fake.Vocabulary(), fake.Voice()) as session:
            session.agent = fake.agent(generator)
            with self.assertRaisesRegex(ValueError, "recognizer_open"):
                run.measure(session, "pending", {"asr_closed": False}, 0)
            trace, (trial, prompt, pcm) = request(session, 2)
        altered = pcm.copy()
        altered[3] = 0.125
        with self.assertRaisesRegex(ValueError, "unapproved_response"):
            run.verify_delivery(trace, trial, prompt, altered, CONTRACT)
        trace["delivery"]["mode"] = "whole"
        with self.assertRaises(ValueError):
            run.verify_delivery(trace, trial, prompt, pcm, CONTRACT)


class Safety(unittest.TestCase):
    def test_stream_closes_every_cache_and_lease_on_success_and_aborted_generation(self):
        lease = SimpleNamespace(vocab=248320, _head=None, _decoder=object(), _cache=None,
                                _text=SimpleNamespace(make_cache=lambda: [object()] * 24))

        def release():
            lease._decoder = lease._cache = None

        def decision(tokens, cache, tone):
            lease._cache = cache
            return fake.STOPS[0]

        lease.close = Mock(side_effect=release)
        lease._decision = decision
        generator = Mock()
        generator.stream.side_effect = lambda p, c, s, n: TokenStream(lease, p, None, s, n)
        adapter = run.FreshStreams(generator)
        with adapter.stream(fake.PROMPT, 2, fake.STOPS, 192) as stream:
            original = stream._cache
            self.assertTrue(next(stream).is_stop)
        self.assertEqual(original, [])
        self.assertEqual(adapter.released, 1)
        generator.invalidate.assert_called_once()
        lease._decoder = object()
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with adapter.stream(fake.PROMPT, 2, fake.STOPS, 192) as stream:
                self.assertIsNot(stream._cache, original)
                raise RuntimeError("abort")
        self.assertTrue(stream.closed)
        self.assertIsNone(lease._decoder)
        self.assertEqual(adapter.released, 1)
        self.assertEqual(lease.close.call_count, 2)

    def test_memory_checkpoint_refuses_pressure_peak_and_unreleased_cache(self):
        usage = SimpleNamespace(resident_bytes=50, physical_bytes=60, peak_physical_bytes=110)
        guard = SimpleNamespace(pressure=Mock(return_value=1), usage=Mock(return_value=usage))
        mx = Mock()
        mx.get_cache_memory.return_value = 10
        with patch.dict(sys.modules, guard_spoken_reasoning=guard), patch.object(
            run.resource, "getrusage", return_value=SimpleNamespace(ru_maxrss=100)
        ):
            log = {}
            with self.assertRaisesRegex(ValueError, "cache_clear"):
                run.checkpoint(log, "cache", mx=mx)
            guard.pressure.return_value = 2
            with self.assertRaisesRegex(ValueError, "host_guard"):
                run.checkpoint(log, "pressure")
            guard.pressure.return_value = 1
            usage.peak_physical_bytes = run.CAP_BYTES + 1
            with self.assertRaisesRegex(ValueError, "host_guard"):
                run.checkpoint(log, "peak")
            self.assertEqual(log["peak"]["peak_physical"], run.CAP_BYTES + 1)

    def test_registration_binds_committed_public_approvals_without_opening_a_run(self):
        with patch.object(run.d46, "receipt", side_effect=AssertionError("Read private table")):
            contract = run.registration()
        self.assertEqual(contract.baseline["input_pcm_sha256"], run.d42.SMOKE)
        self.assertEqual(contract.plan, sha(run.PLAN.read_bytes()))
        with patch.object(run.d46, "receipt", return_value=encoded({
            "stages": {"decode": {"digests": ["0" * 64] * 335}}
        })), self.assertRaisesRegex(ValueError, "sealed_table"):
            run.table(contract)
