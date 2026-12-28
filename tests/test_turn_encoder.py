from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from inkling_duplex.turn_encoder import TurnEncoder


class Stream:
    def __init__(self):
        self.audio = []

    def push(self, audio):
        assert audio.size > 0 and audio.size % 1280 == 0
        self.audio.append(audio.copy())


class Encoder:
    def __init__(self):
        self.streams = []

    def stream(self):
        s = Stream()
        self.streams.append(s)
        return s


class Turn:
    def __init__(self):
        self.chunks = []
        self.status = "ok"
        self.cancelled = False

    def push(self, chunk):
        self.chunks.append(chunk.copy())

    def finish_text(self):
        return "We made it"

    def cancel(self):
        self.cancelled = True

    def finish(self):
        return SimpleNamespace(status=self.status, speech=SimpleNamespace(text=self.finish_text()))


class Recognizer:
    closed = False

    def begin(self):
        self.turn = Turn()
        return self.turn

    def close(self):
        self.closed = True


class TwoEncoders(TestCase):
    def setUp(self):
        self.acoustic = Encoder()
        self.recognizer = Recognizer()
        self.source = TurnEncoder(self.acoustic)
        self.clock = self.source.attach(self.recognizer)
        self.pcm = np.linspace(-1, 1, 1280 * 4 + 359, dtype=np.float32)
        self.text = "We made it"

    def play(self, samples, size=512, status="ok"):
        item = self.clock.begin()
        self.recognizer.turn.status = status
        for i in range(0, len(samples), size):
            item.push(samples[i : i + size])
        self.assertEqual(item.finish_text(), self.text)
        self.assertEqual(item.finish().status, status)
        item.cancel()
        self.assertTrue(self.recognizer.turn.cancelled)
        np.testing.assert_array_equal(np.concatenate(self.recognizer.turn.chunks), samples)

    def test_streams_before_final_and_returns_exactly_once(self):
        item = self.clock.begin()
        item.push(self.pcm[:1280])
        self.assertEqual(len(self.acoustic.streams[0].audio), 1)
        item.push(self.pcm[1280:])
        item.finish()
        item.cancel()
        s, where = self.source.take(self.pcm.copy(), self.text)
        self.assertIs(s, self.acoustic.streams[0])
        self.assertEqual(where, "stream")
        np.testing.assert_array_equal(np.concatenate(s.audio), self.pcm[:5120])
        self.assert_fallback(self.pcm, self.text)

    def assert_fallback(self, pcm, text):
        count = len(self.acoustic.streams)
        s, where = self.source.take(pcm, text)
        self.assertEqual(len(self.acoustic.streams), count + 1)
        self.assertEqual(where, "replay")
        np.testing.assert_array_equal(np.concatenate(s.audio), pcm[: len(pcm) // 1280 * 1280])

    def test_chunk_sizes_and_short_tails(self):
        for size in (1, 320, 512, 1280, 6400):
            with self.subTest(size=size):
                self.play(self.pcm, size)
                s, where = self.source.take(self.pcm, self.text)
                self.assertEqual(where, "stream")
                np.testing.assert_array_equal(np.concatenate(s.audio), self.pcm[:5120])

    def test_mismatches_including_tail_always_consume_the_entry(self):
        for pos in (5, -1, None):
            self.play(self.pcm)
            pcm = self.pcm.copy()
            if pos is not None:
                pcm[pos] *= -1
            self.assert_fallback(pcm, self.text if pos is not None else "Edited transcript")
            self.assert_fallback(self.pcm, self.text)

    def test_cancel_and_failed_asr_and_next_begin_dont_reuse(self):
        self.play(self.pcm)
        item = self.clock.begin()
        item.push(self.pcm)
        item.cancel()
        self.assert_fallback(self.pcm, self.text)
        self.play(self.pcm, status="missing")
        self.assert_fallback(self.pcm, self.text)
        self.play(self.pcm)
        self.play(-self.pcm)
        self.assert_fallback(self.pcm, self.text)

    def test_previous_callback_cannot_publish_after_supersession(self):
        stale = self.clock.begin()
        stale.push(self.pcm)
        self.play(-self.pcm)
        stale.finish()
        stale.cancel()
        s, where = self.source.take(-self.pcm, self.text)
        self.assertEqual(where, "stream")
        np.testing.assert_array_equal(np.concatenate(s.audio), -self.pcm[:5120])

    def test_close_invalidates_and_allows_new_reader(self):
        with self.assertRaises(RuntimeError):
            self.source.attach(Recognizer())
        self.play(self.pcm)
        self.clock.close()
        self.assertTrue(self.recognizer.closed)
        self.source.attach(Recognizer())
        self.assert_fallback(self.pcm, self.text)

    def test_overlong_and_subtick_audio_passes_to_asr_without_cache(self):
        for pcm in (self.pcm[:600], np.ones(480001, np.float32)):
            self.play(pcm, len(pcm))
            with self.assertRaises(ValueError):
                self.source.take(pcm, self.text)
            self.assert_fallback(self.pcm, self.text)

    def test_incompatible_inputs_do_not_reach_encoder(self):
        for invalid in (
            np.full_like(self.pcm, np.nan),
            self.pcm.astype(np.float64),
            self.pcm[:, None],
            self.pcm[:0],
        ):
            with self.assertRaises(ValueError):
                self.source.take(invalid, self.text)
            turn = self.clock.begin()
            with self.assertRaises(ValueError):
                turn.push(invalid)
            turn.cancel()
        self.assertFalse(any(s.audio for s in self.acoustic.streams))

    def test_endpoint_only_mode_is_available_without_attaching_an_asr(self):
        endpoint = TurnEncoder(self.acoustic)
        self.assertEqual(endpoint.take(self.pcm, self.text)[1], "replay")
