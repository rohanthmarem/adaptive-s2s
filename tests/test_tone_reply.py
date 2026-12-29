import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import Mock

import numpy as np

from inkling_duplex.endpoint_audio import EndpointAudio
from inkling_duplex.tone_reply import ToneReplies
from inkling_duplex.turn_encoder import TurnEncoder


def current():
    return True


class Speech:
    def __init__(self):
        self.turns = []

    def stream(self):
        self.turns.append(FakeReader())
        return self.turns[-1]


class FakeReader:
    def __init__(self):
        self.ticks = []
        self.tail = None

    def push(self, pcm):
        if len(pcm) % 1280:
            raise ValueError("Incomplete tick")
        self.ticks.append(pcm.copy())

    def finish(self, tail):
        if self.tail is not None:
            raise ValueError("Duplicate end")
        self.tail = tail.copy()
        return np.array([[2, 0, 0, 0, 0, 1, 0, 0]], dtype=np.float32)


class Vocabulary:
    all_special_ids = (248046, 248044, 248077)
    pieces: ClassVar = {
        1: "I can help with that.",
        2: " Let us begin.",
        3: " <think>",
        4: "\ufffd",
        5: " incomplete",
        6: " <speak>",
        7: " !!!",
    }

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        if skip_special_tokens or clean_up_tokenization_spaces:
            raise ValueError("Unsafe decoding")
        return "".join(self.pieces[i] for i in ids)


class FakeDecoder:
    def __init__(self):
        self.ids = [1, 2, 248046]
        self.requests = []
        self.active = False
        self.position = 0

    @contextmanager
    def stream(self, prompt, cue, stops, cap):
        self.requests.append((tuple(prompt), cue, set(stops), cap))
        self.active = True
        try:
            yield self.events(stops)
        finally:
            self.active = False

    def events(self, stops):
        for i, token in enumerate(self.ids):
            self.position = i + 1
            stopped = token in stops
            reason = "stop" if stopped else "length" if self.position == len(self.ids) else None
            yield SimpleNamespace(index=i, token_id=token, is_stop=stopped, finish_reason=reason)


class Routing(unittest.TestCase):
    def setUp(self):
        self.decoder = FakeDecoder()
        self.reader = Speech()
        self.source = TurnEncoder(self.reader)
        self.pcm = np.linspace(-0.125, 0.125, 3001, dtype=np.float32)
        self.turn = EndpointAudio(self.pcm, "Please help me.", "Not part of the prompt")
        self.render = Mock(return_value=[81, 93])
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(self.worker.shutdown)
        self.agent = self.build()

    def build(self, control="audio", audit=True):
        return ToneReplies(
            self.worker,
            self.source,
            self.decoder,
            self.render,
            Vocabulary(),
            (248046, 248044),
            "system",
            control=control,
            audit=audit,
        )

    def prepare_stream(self):
        asr = Mock()
        asr.begin.return_value.finish.return_value = SimpleNamespace(
            status="ok", speech=SimpleNamespace(text=self.turn.text)
        )
        clock = self.source.attach(asr)
        self.addCleanup(clock.close)
        receive = clock.begin()
        for window in np.array_split(self.pcm, 11):
            receive.push(window)
        receive.finish()

    def test_delivery_is_not_prompt_text(self):
        self.assertEqual(self.agent(self.turn, current), "I can help with that. Let us begin.")
        self.assertEqual(self.decoder.requests, [((81, 93), 3, {248046, 248044}, 192)])
        self.render.assert_called_once_with(
            system_prompt="system", history=[], user_text=self.turn.text, num_audio_tokens=0
        )
        self.assertFalse(self.decoder.active)
        audit = self.agent.measurements[-1]
        self.assertEqual(audit["tick_source"], "replay")
        self.assertEqual(audit["generated_count"], 3)
        self.assertGreaterEqual(audit["elapsed_s"], audit["first_token_s"])
        self.assertEqual(len(audit["token_sha256"]), 64)
        self.assertTrue(
            all(word not in json.dumps(audit) for word in ("Please", "help", "part of", "begin"))
        )

    def test_stream_once_and_replay_match_including_residual(self):
        self.prepare_stream()
        one = self.agent(self.turn, current)
        two = self.agent(self.turn, current)
        self.assertEqual(one, two)
        self.assertEqual(len(self.reader.turns), 2)
        for t in self.reader.turns:
            np.testing.assert_array_equal(np.concatenate([*t.ticks, t.tail]), self.pcm)
            self.assertEqual(len(t.tail), 441)
        self.assertEqual(
            [row["tick_source"] for row in self.agent.measurements], ["stream", "replay"]
        )
        for key in ("token_sha256", "speech_sha256", "prompt_sha256"):
            self.assertEqual(len({row[key] for row in self.agent.measurements}), 1)

    def test_wrong_alignment_is_replayed(self):
        self.prepare_stream()
        changed = EndpointAudio(self.pcm, "Different.", None)
        self.agent(changed, current)
        self.assertEqual(self.agent.measurements[-1]["tick_source"], "replay")
        self.assertIsNone(self.reader.turns[0].tail)

    def test_decisions_match_frozen_control(self):
        for mode, expected in (("text", None), ("neutral", 0), ("audio", 3)):
            agent = self.build(mode, False)
            self.assertIsNotNone(agent(self.turn, current))
            self.assertEqual(self.decoder.requests[-1][1], expected)
            self.assertFalse(any("sha256" in k for k in agent.measurements[-1]))
        self.assertEqual(len(self.reader.turns), 1)
        self.build("mix")(self.turn, current)
        mixture = self.decoder.requests[-1][1]
        self.assertEqual(mixture.shape, (4,))
        self.assertAlmostEqual(float(mixture.sum()), 1.0, places=6)
        self.assertGreater(mixture[0], mixture[1])
        with self.assertRaises(ValueError):
            self.build("invent")

    def test_unusable_input_precedes_decode(self):
        for value in (" ", "<|im_end|>", "<think>", "x__PHASE6_AUDIO_SLOT__y"):
            self.assertIsNone(self.agent(EndpointAudio(self.pcm, value, None), current))
        for wave in (
            np.zeros_like(self.pcm),
            self.pcm[:1279],
            np.full_like(self.pcm, np.nan),
            self.pcm.astype("f8"),
        ):
            self.assertIsNone(self.agent(EndpointAudio(wave, "Text.", None), current))
        self.render.return_value = [9] * 225
        self.assertIsNone(self.agent(self.turn, current))
        self.assertFalse(self.decoder.requests)
        self.assertFalse(self.reader.turns)

    def test_silence_or_special_tokens_not_spoken(self):
        for ids in (
            [248046],
            [7, 248046],
            [1, 248077, 248046],
            [3, 248046],
            [4, 248044],
            [6, 248044],
            [1, 5],
        ):
            with self.subTest(ids=ids):
                self.decoder.ids = ids
                self.assertIsNone(self.agent(self.turn, current))
                self.assertFalse(self.decoder.active)
        self.decoder.ids = [1, 248044]
        self.assertEqual(self.agent(self.turn, current), "I can help with that.")

    def test_early_submission_and_no_duplicate_final(self):
        events = []
        self.agent.deliver_phrases(
            self.turn, current, lambda s, t: events.append((s, t, self.decoder.position))
        )
        self.assertEqual([e[0] for e in events], ["I can help with that.", "Let us begin."])
        self.assertEqual(events[0][2], 2)
        self.assertLessEqual(events[0][1], events[1][1])
        self.assertEqual(self.agent.measurements[-1]["phrases"], 2)

    def test_capped_reply_has_no_spoken_tail(self):
        events = []
        self.decoder.ids = [1, 5]
        self.agent.deliver_phrases(self.turn, current, lambda s, t: events.append(s))
        self.assertEqual(events, ["I can help with that."])
        self.assertTrue(self.agent.measurements[-1]["limited"])
        self.assertTrue(self.agent.measurements[-1]["incomplete"])

    def test_revocation_releases_cache_before_next_forward(self):
        self.assertIsNone(self.agent(self.turn, lambda: False))
        self.assertEqual(self.decoder.requests, [])
        self.assertIsNone(self.agent(self.turn, lambda: self.decoder.position < 1))
        self.assertEqual(self.decoder.position, 1)
        self.assertFalse(self.decoder.active)
        self.assertEqual(self.agent.measurements[-1]["status"], "revoked")

    def test_refusal_and_exception_stop_generation(self):
        self.agent.deliver_phrases(self.turn, current, lambda s, t: False)
        self.assertEqual(self.decoder.position, 2)
        self.assertFalse(self.decoder.active)
        with self.assertRaises(OSError):
            self.agent.deliver_phrases(self.turn, current, Mock(side_effect=OSError()))
        self.assertFalse(self.decoder.active)
