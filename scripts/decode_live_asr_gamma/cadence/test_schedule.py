import unittest
from unittest.mock import Mock

from inkling_duplex.turns import TurnSettings, TurnTaker

from .schedule import MAX_SAMPLES, PACKET, RATE, STOP, Schedule, ScheduledEngine, stock_budget


def replay(lengths, lead=0):
    clock = Schedule()
    settings = TurnSettings(end_silence_s=0.608, speculate=False)
    taker = TurnTaker(settings, lambda a, b: "", lambda a, b: 1.0)
    inputs = [0.0] * lead
    for i, length in enumerate(lengths):
        inputs.extend([1.0 if i % 2 == 0 else 0.0] * length)
    for i, probability in enumerate(inputs, 1):
        t = i * PACKET / RATE
        events = taker.step(t, probability, PACKET / RATE, False)
        if not taker.turn_open and not events:
            continue
        samples = int(t * RATE) - int(taker.turn_start * RATE)
        voiced = round(taker.voiced * RATE / PACKET)
        quiet = round((t - taker.last_voice) * RATE / PACKET)
        clock.observe(samples, voiced, quiet)
        if [e.kind for e in events] != (["endpoint"] if clock.closed else []):
            raise AssertionError("Clock does not follow the live endpoint")
    return clock


class Stream:
    def __init__(self):
        self.started = self.closed = self.stopped = 0
        self.samples = 0
        self.refreshes = []
        self.result = object()

    def start(self):
        self.started += 1

    def add_audio(self, audio, sample_rate):
        if sample_rate != RATE or audio != range(self.samples, self.samples + len(audio)):
            raise AssertionError("Changed source samples")
        self.samples += len(audio)

    def update_transcription(self):
        self.refreshes.append(self.samples)
        return object()

    def stop(self):
        self.stopped += 1
        return self.result

    def close(self):
        self.closed += 1


def session(clock):
    inner = Stream()
    factory = Mock()
    factory.create_stream.return_value = inner
    stream = ScheduledEngine(factory, clock).create_stream(update_interval=1.0)
    factory.create_stream.assert_called_once_with(update_interval=30.0)
    stream.start()
    return stream, inner


def consume(clock, *, cancel=False):
    stream, inner = session(clock)
    for i in range(0, clock.submitted, PACKET):
        stream.add_audio(range(i, min(i + PACKET, clock.submitted)), sample_rate=RATE)
    if not cancel and stream.stop() is not inner.result:
        raise AssertionError("Published a draft as final")
    stream.close()
    if (inner.started, inner.stopped, inner.closed) != (1, int(not cancel), 1):
        raise AssertionError("Unexpected stream lifetime")
    return inner


class ScheduleTest(unittest.TestCase):
    def test_control_budget_counts_short_final_packet(self):
        self.assertEqual([stock_budget(n) for n in (0, 15999, 16000, 16384, 32383, 32384)], [0, 0, 1, 1, 1, 2])

    def test_fixed_endpoint_with_a_late_second_update(self):
        clock = replay([45, STOP])
        inner = consume(clock)
        self.assertEqual(inner.refreshes, [32 * PACKET, 53 * PACKET])
        self.assertEqual(inner.samples, 64 * PACKET)
        self.assertEqual([(p.quiet, p.refresh) for p in clock.executed], [(0, "first"), (8, "pause")])

    def test_not_enough_budget_for_a_second_update(self):
        self.assertEqual(consume(replay([44, STOP])).refreshes, [32 * PACKET])

    def test_fractional_prefix_and_final_packet(self):
        clock = replay([35, STOP], lead=12)
        inner = consume(clock)
        self.assertLessEqual(abs(inner.samples - (54 * PACKET + 4800)), 1)
        self.assertEqual(inner.refreshes, [32 * PACKET, 52 * PACKET])

    def test_one_to_three_voiced_frames_are_never_muted_by_schedule(self):
        for count in (1, 2, 3):
            clock = replay([count, STOP], lead=12)
            self.assertTrue(clock.closed)
            inner = consume(clock)
            self.assertEqual(inner.samples, clock.received)
            expected = [min(32 * PACKET, clock.received)] if clock.received >= RATE else []
            self.assertEqual(inner.refreshes, expected)

    def test_interrupted_pause_stays_one_turn_even_when_worker_runs_late(self):
        clock = replay([45, 8, 30, STOP])
        inner = consume(clock)
        self.assertEqual(inner.refreshes, [n * PACKET for n in (32, 53, 91)])
        self.assertEqual(inner.samples, 102 * PACKET)

    def test_resumed_before_refresh_cannot_rewrite_an_earlier_packet(self):
        clock = replay([45, 7, 31, STOP])
        self.assertEqual(consume(clock).refreshes, [n * PACKET for n in (32, 72, 91)])
        self.assertEqual([p.refresh for p in clock.executed], ["first", "speaking", "pause"])

    def test_spacing_and_budget_all_phases(self):
        for lead in (0, 12):
            for speech in range(1, 130):
                with self.subTest(lead=lead, speech=speech):
                    clock = replay([speech, STOP], lead)
                    inner = consume(clock)
                    self.assertLessEqual(len(inner.refreshes), stock_budget(inner.samples))
                    self.assertEqual(inner.samples, clock.received)
                    for before, after in zip(clock.executed, clock.executed[1:]):
                        self.assertGreaterEqual(after.end - before.end, 8192)
                        self.assertLessEqual(after.end, after.observed)
                        self.assertLess(after.observed - after.end, PACKET)
                        self.assertIn(after.quiet, (0, 8))

    def test_cancel_does_not_stop_or_reuse_an_old_turn(self):
        older = replay([45, 8])
        newer = replay([5, STOP])
        self.assertEqual(consume(older, cancel=True).stopped, 0)
        self.assertEqual(consume(newer).refreshes, [])
        self.assertFalse(older.closed)

    def test_incomplete_packet_or_unobserved_audio_cannot_finalize(self):
        clock = replay([45, STOP])
        stream, inner = session(clock)
        with self.assertRaises(ValueError):
            stream.stop()
        with self.assertRaises(ValueError):
            stream.add_audio(range(511), RATE)
        self.assertEqual((inner.samples, inner.stopped), (0, 0))
        with self.assertRaises(ValueError):
            Schedule().take(PACKET)

    def test_changed_control_or_sample_rate_refused(self):
        with self.assertRaises(ValueError):
            ScheduledEngine(Mock(), Schedule()).create_stream(update_interval=0.5)
        stream, inner = session(replay([45, STOP]))
        with self.assertRaises(ValueError):
            stream.add_audio(range(PACKET), 8000)
        self.assertEqual(inner.samples, 0)

    def test_bad_or_reused_capture_observation_refused(self):
        for bad in ((513, 1, 0), (1024, 1, 2), (1024, 3, 0), (1024, 1, 1.0), (MAX_SAMPLES + 1, 2, 0)):
            clock = Schedule()
            clock.observe(PACKET, 1, 0)
            with self.assertRaises(ValueError):
                clock.observe(*bad)
        with self.assertRaises(ValueError):
            replay([1, STOP]).observe(21 * PACKET, 2, 0)
