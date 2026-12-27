from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from decode_live_asr_gamma import pipeline as p

from inkling_duplex.speech import RecognizedSpeech


class ClockTests(unittest.TestCase):
    def test_real_ctc_paths_on_constructed_scores(self):
        from adaptive_s2s.tick_alignment import SYMBOLS, intervals

        labels = "_i__|_a_m___"
        logits = np.full((len(labels), len(SYMBOLS)), -25, dtype="f")
        for i, k in enumerate(labels):
            logits[i, SYMBOLS.index(k)] = 0
        head = SimpleNamespace(align=intervals)
        out = p.retime(head, logits, "I am.", 0.24)
        self.assertEqual(out.status, "ok")
        self.assertEqual(tuple(w[0] for w in out.speech.words), ("I", "am."))
        self.assertLessEqual(out.speech.words[0][2], out.speech.words[1][1])
        self.assertEqual(p.retime(head, logits, "too many letters for these frames", 0.24).status, "no_path")

    def test_expansion_returns_to_original_surfaces_without_rewriting_numbers(self):
        plan = p.pronounced("“ We’re   re-testing 23 % of it. ”")
        self.assertEqual(plan.surfaces, ("“ We’re", "re-testing", "23 %", "of", "it. ”"))
        self.assertEqual(plan.labels, ("we're", "re", "testing", "twenty", "three", "of", "it"))
        spoken = p.place(plan, [(i / 10, (i + 1) / 10) for i in range(7)], 1)
        self.assertEqual(spoken.text, "“ We’re re-testing 23 % of it. ”")
        self.assertEqual(spoken.words[1], ("re-testing", 0.1, 0.3))
        self.assertEqual(spoken.words[2], ("23 %", 0.3, 0.5))

    def test_no_invented_times_on_an_empty_or_impossible_path(self):
        hidden = np.zeros((1, 3), np.float32)
        head = MagicMock()
        for answer, reason in [
            ("", "empty"),
            ("3:30 pm", "unsupported"),
            ("~", "unsupported"),
            ("hello", "no_path"),
        ]:
            head.align.return_value = None
            got = p.retime(head, hidden, answer, 0.08)
            self.assertEqual(got.speech, RecognizedSpeech(answer, ()))
            self.assertEqual(got.status, reason)
        head.align.assert_called_once()
        self.assertEqual(p.retime(head, hidden, "hello", 15.1).status, "over_window")
        self.assertEqual(p.retime(head, None, "hello", 0.04).status, "no_ticks")

    def test_rejects_invalid_spans_including_bad_internal_pieces(self):
        good = [(0.1, 0.2), (0.2, 0.3)]
        for bad in [
            [(0, 0.4)],
            [(0.1, 0.25), (0.2, 0.3)],
            [(float("nan"), 0.1), good[1]],
            [good[0], (0.3, 0.41)],
        ]:
            self.assertIsNone(p.place(p.pronounced("re-test"), bad, 0.4))

    def test_repeated_words_do_not_merge(self):
        plan = p.pronounced("Uh uh yes.")
        got = p.place(plan, [(0.01, 0.1), (0.15, 0.2), (0.2, 0.25)], 0.25)
        self.assertEqual([w[0] for w in got.words], ["Uh", "uh", "yes."])


class Frames:
    def __init__(self):
        self.segments = []
        self.chunks = []

    def push(self, frame):
        self.chunks.append(frame.copy())
        self.segments.append(frame.reshape(1, -1, 1280)[:, :, :2].copy())


class StreamingTests(unittest.TestCase):
    def setUp(self):
        self.decoder = MagicMock()
        self.stream = self.decoder.begin.return_value
        self.stream.finish.return_value = RecognizedSpeech("I know", (("I", 99, 100), ("know", 100, 101)))
        self.encoder = SimpleNamespace(stream=Frames)
        self.clock = MagicMock()
        self.clock.align.return_value = [(0.01, 0.05), (0.07, 0.15)]
        self.model = p.StreamingASR(self.decoder, self.encoder, self.clock)

    def test_text_can_be_taken_before_word_cues_and_does_not_inherit_bad_native_times(self):
        turn = self.model.begin()
        turn.push(np.zeros(2801, dtype=np.float32))
        self.assertEqual(turn.finish_text(), "I know")
        self.clock.align.assert_not_called()
        self.stream.finish.assert_called_once()
        result = turn.finish()
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.speech.words, (("I", 0.01, 0.05), ("know", 0.07, 0.15)))
        self.stream.finish.assert_called_once()
        self.clock.align.assert_called_once()
        with self.assertRaises(RuntimeError):
            turn.finish()

    def test_partial_frames_do_not_duplicate_or_use_future_audio(self):
        for step in (1, 511, 512, 1280, 4096):
            turn = self.model.begin()
            frame = turn.features
            x = np.arange(3403, dtype=np.float32) / 10000
            for i in range(0, len(x), step):
                block = x[i : i + step].copy()
                turn.push(block)
                block[:] = 0
                self.assertEqual(sum(map(len, frame.chunks)), min(len(x), i + step) // 1280 * 1280)
            turn.finish()
            np.testing.assert_array_equal(np.concatenate(frame.chunks), x[:2560])
            inputs = self.clock.align.call_args.args
            np.testing.assert_array_equal(inputs[0], x[:2560].reshape(2, 1280)[:, :2])
            self.assertEqual(inputs[1], ("i", "know"))
            self.assertEqual(inputs[2], len(x) / 16000)

    def test_no_overlapping_turn_or_audio_after_final(self):
        turn = self.model.begin()
        with self.assertRaises(RuntimeError):
            self.model.begin()
        turn.push(np.zeros(2801, dtype="f"))
        turn.finish_text()
        with self.assertRaises(RuntimeError):
            turn.push(np.zeros(512, dtype="f"))
        turn.cancel()
        with self.assertRaises(RuntimeError):
            turn.finish()
        successor = self.model.begin()
        turn.cancel()
        successor.cancel()
        self.clock.align.assert_not_called()

    def test_cancel_and_shutdown_do_not_flush(self):
        turn = self.model.begin()
        self.model.close()
        self.stream.cancel.assert_called_once()
        self.stream.finish.assert_not_called()
        with self.assertRaises(RuntimeError):
            turn.finish_text()
        with self.assertRaises(RuntimeError):
            self.model.begin()

    def test_malformed_input_and_decoder_exceptions_release_state(self):
        for x in [np.zeros((2, 2)), np.zeros(512, dtype=np.int16), np.array([np.inf])]:
            with self.assertRaises(ValueError):
                self.model.begin().push(x)
        self.stream.finish.side_effect = RuntimeError("stop failed")
        with self.assertRaisesRegex(RuntimeError, "stop failed"):
            self.model.begin().finish()
        self.model.begin().cancel()

    def test_no_alignment_control_never_calls_encoder(self):
        model = p.StreamingASR(self.decoder)
        turn = model.begin()
        turn.push(np.zeros(3000, dtype="f"))
        final = turn.finish()
        self.assertEqual(final.speech, RecognizedSpeech("I know", ()))
        self.assertEqual(final.status, "text_only")
