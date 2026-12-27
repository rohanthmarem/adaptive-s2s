from unittest import TestCase

import torch

from inkling_duplex.apple_generation import audio_span, greedy_ids
from inkling_duplex.qwen_audio_bridge import QWEN35_AUDIO_END_ID as END
from inkling_duplex.qwen_audio_bridge import QWEN35_AUDIO_PAD_ID as AUDIO
from inkling_duplex.qwen_audio_bridge import QWEN35_AUDIO_START_ID as START
from inkling_duplex.timed_bridge import TimedBridge
from inkling_duplex.utterance_bridge import SlotConfig, UtteranceBridge


class NativeEmbeddings(TestCase):
    def setUp(self):
        self.prompt = torch.tensor([[7, START, AUDIO, AUDIO, END, 5]])
        self.features = torch.tensor(
            [[[1.0, 2.0, 0.32, 0.32, 0.1, 0.4], [2.0, 1.0, 0.4, 0.08, 0.4, 0.6]]]
        )
        self.width = 8
        training = torch.cat((self.features, self.features * 2))
        self.timed = TimedBridge.from_chunks(SlotConfig(6, 1, 4, 8, AUDIO), training, 0.02)
        self.fixed = UtteranceBridge.create(SlotConfig(6, 2, 4, 8, AUDIO), training, None, 0.02)

    def test_exact_valid_slice_reproduces_torch_injection(self):
        for model in (self.fixed, self.timed):
            for zero in (False, True):
                with self.subTest(model=type(model).__name__, zero=zero):
                    start, values = audio_span(self.prompt, self.width, model, self.features, zero)
                    self.assertEqual(start, 2)
                    self.assertEqual(values.shape, (1, 2, 8))
                    base = torch.arange(48).reshape(1, 6, 8).half()
                    expected = model.inject(self.prompt, base, self.features, zero=zero)
                    actual = base.clone()
                    actual[:, start : start + 2] = torch.from_numpy(values)
                    self.assertTrue(torch.equal(actual, expected))

    def test_plain_text_cannot_swallow_acoustic_controls(self):
        text = torch.tensor([[1, 3, 6, 4]])
        self.assertIsNone(audio_span(text, 8))
        for bridge, slots, zero in (
            (self.timed, self.features, False),
            (None, self.features, False),
            (None, None, True),
        ):
            with self.assertRaises(ValueError):
                audio_span(text, 8, bridge, slots, zero)

    def test_only_one_contiguous_wrapped_span_is_allowed(self):
        for ids in (
            [],
            [AUDIO, AUDIO],
            [START, AUDIO, AUDIO],
            [START, AUDIO, 4, AUDIO, END],
            [START, AUDIO, END, START, AUDIO, END],
            [START, START, AUDIO, AUDIO, END],
            [START, AUDIO, AUDIO, END, END],
            [1, START, AUDIO, END],
        ):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                audio_span(torch.tensor([ids]), 8, self.fixed, self.features)
        with self.assertRaises(ValueError):
            audio_span(self.prompt, 8)
        with self.assertRaises(ValueError):
            audio_span(self.prompt.repeat(2, 1), 8, self.timed, self.features)
        with self.assertRaises(ValueError):
            audio_span(self.prompt, 9, self.fixed, self.features)
        with self.assertRaises(ValueError):
            audio_span(self.prompt, 8, self.timed, None)

    def test_partial_tail_is_a_token_and_padding_is_not(self):
        padded = torch.nn.functional.pad(self.features, (0, 0, 0, 1))
        first, values = audio_span(self.prompt, 8, self.timed, padded)
        self.assertEqual(first, 2)
        self.assertEqual(values.shape, (1, 2, 8))
        with self.assertRaises(ValueError):
            audio_span(torch.tensor([[START, AUDIO, AUDIO, AUDIO, END]]), 8, self.timed, padded)
        padded[0, 2, 0] = float("inf")
        with self.assertRaises(ValueError):
            audio_span(self.prompt, 8, self.timed, padded)

    def test_stop_counts_and_bound_never_exhaust_extra_step(self):
        for limit, sequence, wanted in ((4, [1, 8], [1, 8]), (2, [1, 2, 9], [1, 2]), (1, [9], [9])):
            stream = iter(sequence)
            seen = []

            def step(last, seen=seen, stream=stream):
                seen.append(last)
                return next(stream)

            output, first, elapsed = greedy_ids(step, [8, 9], limit)
            self.assertEqual(output, wanted)
            self.assertEqual(seen, [None] + wanted[:-1])
            self.assertTrue(0 <= first <= elapsed)
        for stops, limit in (([], 3), ([3], 0), ([3], -1)):
            with self.assertRaises(ValueError):
                greedy_ids(self.fail, stops, limit)
