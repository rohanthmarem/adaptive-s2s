import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from scripts import v6_tone_listen as listen


def pcm(n):
    return np.random.default_rng(8539).normal(0, 0.04, n).astype(np.float32)


class Trace:
    def __init__(self):
        self.blocks = []

    def push(self, samples):
        if (
            samples.dtype != np.float32
            or not samples.flags.c_contiguous
            or not samples.flags.writeable
        ):
            raise AssertionError("Invalid PCM storage")
        self.blocks.extend(samples.reshape(-1, 1280).copy())

    def scores(self):
        value = np.sum(self.blocks, dtype=np.float32)
        heads = np.arange(-12, 12, dtype=np.float32).reshape(3, 8) + value
        return SimpleNamespace(numpy=lambda: heads)


class ListenerTests(unittest.TestCase):
    def setUp(self):
        self.traces = []

        def stream():
            self.traces.append(Trace())
            return self.traces[-1]

        self.reader = listen.Reader("gated", SimpleNamespace(stream=stream))

    def test_exact_pcm_coverage_and_pre_softmax_seed_mean(self):
        for size in (1, 319, 320, 1279, 1280, 1281, 2559, 2560, 2561, 4107):
            with self.subTest(size=size):
                samples = pcm(size)
                result = listen.read(self.reader, samples)
                full = np.zeros(((size + 1279) // 1280) * 1280, np.float32)
                full[:size] = samples
                np.testing.assert_array_equal(np.concatenate(self.traces[-1].blocks), full)
                expected = np.arange(-4, 4, dtype=np.float32) + full.sum()
                self.assertEqual(result.shape, (1, 8))
                self.assertEqual(result.dtype, np.float32)
                np.testing.assert_allclose(result, expected[None], rtol=0, atol=2e-6)

    def test_chunked_input_and_nonempty_final_tail_only(self):
        for n in (0, 1, 1279):
            samples = pcm(3840 + n)
            turn = self.reader.stream()
            first = turn.push(samples[:1280])
            np.testing.assert_array_equal(first, listen.read(self.reader, samples[:1280]))
            turn.push(samples[1280:3840])
            final = turn.finish(samples[3840:])
            np.testing.assert_array_equal(final, listen.read(self.reader, samples))
            with self.assertRaises(ValueError):
                turn.finish()

    def test_repeated_and_interleaved_turns_have_no_history_or_aliasing(self):
        a, b = pcm(2560), pcm(1280) * 2
        first, second = self.reader.stream(), self.reader.stream()
        out = first.push(a)
        out[:] = np.nan
        second.push(b)
        np.testing.assert_array_equal(first.finish(), listen.read(self.reader, a))
        np.testing.assert_array_equal(second.finish(), listen.read(self.reader, b))
        np.testing.assert_array_equal(listen.read(self.reader, a), listen.read(self.reader, a))

    def test_cancellation_and_empty_finalization(self):
        turn = self.reader.stream()
        turn.push(pcm(1280))
        turn.cancel()
        turn.cancel()
        with self.assertRaises(ValueError):
            turn.push(pcm(1280))
        with self.assertRaises(ValueError):
            turn.finish(pcm(2))
        with self.assertRaises(ValueError):
            self.reader.stream().finish()
        np.testing.assert_array_equal(
            self.reader.stream().finish(pcm(1)), listen.read(self.reader, pcm(1))
        )

    def test_bad_packets_discard_pending_turn(self):
        for method, bad in (
            ("push", pcm(0)),
            ("push", pcm(100)),
            ("push", pcm(1281)),
            ("finish", pcm(1280)),
            ("finish", pcm(1).astype(np.float64)),
            ("finish", np.array([np.nan], np.float32)),
        ):
            turn = self.reader.stream()
            turn.push(pcm(1280))
            with self.assertRaises(ValueError):
                getattr(turn, method)(bad)
            with self.assertRaises(ValueError):
                turn.finish()

    def test_invalid_input_is_never_treated_as_silence(self):
        for bad in (
            None,
            [],
            pcm(0),
            pcm(8).astype(np.float16),
            pcm(8).astype(np.float64),
            pcm(8).astype(np.int16),
            pcm(8).reshape(2, 4),
            np.ma.array(pcm(8), mask=[True] * 8),
            np.array([np.inf], np.float32),
        ):
            with self.assertRaises(ValueError):
                listen.read(self.reader, bad)
        self.assertFalse(self.traces)

    def test_readonly_and_strided_pcm_are_preserved(self):
        samples = pcm(5123)[::-2]
        original = samples.copy()
        samples.setflags(write=False)
        np.testing.assert_array_equal(
            listen.read(self.reader, samples), listen.read(self.reader, original)
        )
        np.testing.assert_array_equal(samples, original)

    def test_bad_scores_never_escape_and_failure_closes_turn(self):
        for bad in (
            np.zeros((8, 3), np.float32),
            np.zeros((3, 7), np.float32),
            np.zeros((3, 8), np.float64),
            np.full((3, 8), np.nan, np.float32),
        ):
            turn = self.reader.stream()
            self.traces[-1].scores = lambda: SimpleNamespace(numpy=lambda: bad)
            with self.assertRaises(ValueError):
                turn.push(pcm(1280))
            with self.assertRaises(ValueError):
                turn.finish()
        turn = self.reader.stream()
        with patch.object(self.traces[-1], "push", side_effect=RuntimeError("encoder")):
            with self.assertRaisesRegex(RuntimeError, "encoder"):
                turn.push(pcm(1280))
        with self.assertRaises(ValueError):
            turn.finish()

    def test_no_unregistered_arm_or_probability_fallback(self):
        self.assertEqual(set(listen.ARMS), {"gated", "wide", "small", "late", "pair"})
        for invalid in (None, "", "raw", "guided_medium232", "GATED", ["small"]):
            with self.assertRaises(ValueError):
                listen.load(invalid)


class SyntheticParityTests(unittest.TestCase):
    def test_load_calls_only_the_requested_factory(self):
        import scripts
        import torch

        for arm in listen.ARMS:
            gated, speaker, deep = Mock(), Mock(), Mock()
            with (
                patch.object(scripts, "v6_gated_stream", gated, create=True),
                patch.object(scripts, "v6_speaker_stream", speaker, create=True),
                patch.object(scripts, "v6_deep_voice_stream", deep, create=True),
                patch.object(listen, "_small") as small,
                patch.object(listen, "_late") as late,
                patch.object(torch, "set_num_threads") as threads,
            ):
                reader = listen.load(arm)
            threads.assert_called_once_with(1)
            factories = {
                "gated": gated.build,
                "wide": speaker.build,
                "pair": deep.build,
                "small": small,
                "late": late,
            }
            self.assertEqual(reader.arm, arm)
            self.assertIs(reader.model, factories[arm].return_value)
            for name, factory in factories.items():
                self.assertEqual(factory.call_count, int(name == arm))
            for name, provider in (("gated", gated), ("wide", speaker), ("pair", deep)):
                if name != arm:
                    provider.reader.assert_not_called()
                elif arm == "pair":
                    provider.reader.assert_called_once_with()
                    provider.build.assert_called_once_with(provider.reader.return_value)
                else:
                    provider.reader.assert_called_once_with(arm)
                    provider.build.assert_called_once_with(arm, provider.reader.return_value)

    def test_matched_small_final_ticks_match_full_sequence_with_empty_context(self):
        import torch
        from adaptive_s2s.speaker_views import SpeakerViews, fit_projection
        from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect

        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(871)
            anchor = StreamingAffect(EncoderConfig(width=16, layers=2)).eval()
            heads = tuple((SpeakerViews(8, 16, 24, 0.3, 0.1).eval(), a) for a in (0.5, 1.0, 2.0))
        rows = np.random.default_rng(872).normal(size=(40, 32)).astype(np.float32)
        projection = fit_projection(rows, np.ones(40, bool), 8)
        model = listen._Small(anchor, {"small": projection}, 0.25, heads)
        reader = listen.Reader("small", model)
        samples = pcm(3 * 1280 + 317)
        turn = reader.stream()
        for i in (1280, 2560, 3840):
            result = turn.push(samples[i - 1280 : i])
            np.testing.assert_allclose(
                result, listen.batch_reference(reader, samples[:i]), rtol=0, atol=7e-5
            )
        result = turn.finish(samples[3840:])
        padded = np.pad(samples, (0, 1280 - 317))
        np.testing.assert_allclose(result, listen.batch_reference(reader, padded), rtol=0, atol=7e-5)
        np.testing.assert_array_equal(result, listen.read(reader, samples))
        midway = reader.stream()
        midway.push(samples[:1280])
        midway.cancel()
        np.testing.assert_array_equal(result, listen.read(reader, samples))

    def test_reference_uses_all_taps_in_trained_order_and_inverse_temperatures(self):
        import torch
        from adaptive_s2s.speaker_views import Projection

        names = ("small", "wide_delta", "early", "middle", "final")
        basis = Projection(np.zeros(2), np.ones(2), np.zeros(2), np.eye(2), np.ones(2))

        def encode(x):
            return torch.tensor([[[1.0, 2.0], [3.0, 4.0]]]), None

        def features(x):
            self.assertEqual(tuple(x.shape), (1, 2560))
            self.assertEqual(x[0, 1281:].count_nonzero().item(), 0)
            return x, None

        def context(stem):
            return tuple(stem.new_full((1, 8, 1), value) for value in (4, 5, 6))

        def head(current, previous):
            np.testing.assert_array_equal(current.numpy(), [[2, 1, 3, 1, 4, 0, 5, 0, 6, 0]])
            self.assertEqual(previous.count_nonzero().item(), 0)
            return torch.arange(8, dtype=torch.float32)[None], None

        readout = SimpleNamespace(
            names=names,
            bases=dict.fromkeys(reversed(names), basis),
            power=0,
            heads=[(head, alpha) for alpha in (0.5, 1.0, 3.0)],
        )
        model = SimpleNamespace(
            anchor=SimpleNamespace(encode=encode),
            wave=SimpleNamespace(stem=SimpleNamespace(features=features), context=context),
            widths={"small": 1},
            reader=readout,
        )
        for arm in ("gated", "wide", "late", "pair"):
            scores = listen.batch_reference(listen.Reader(arm, model), pcm(1281))
            np.testing.assert_array_equal(scores, np.arange(8)[None] * 1.5)
