from contextlib import contextmanager, redirect_stderr
from io import StringIO
from threading import get_ident
from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np

from scripts import v6_delivery_call as calls


class DeliveryCall(TestCase):
    def test_requires_an_explicit_audio_source_and_no_mic_logging(self):
        for args in (
            [],
            ["--mic", "--file", "a.wav"],
            ["--mic", "--out", "a"],
            ["--mic", "--mode", "text", "--replay"],
            ["--mic", "--encoder", "pitch_level_clock"],
        ):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                calls.arguments(args)
        opts = calls.arguments(["--file", "example.wav"])
        self.assertEqual(opts.encoder, "wide.all.32677")
        self.assertEqual(opts.asr, "stream")
        self.assertEqual(opts.mode, "audio")
        self.assertFalse(opts.replay)
        self.assertTrue(calls.arguments(["--mic", "--replay"]).replay)

    def test_reference_projection_agrees_with_arrival_order(self):
        import torch

        from adaptive_s2s.affect_runtime import AffectRuntime
        from adaptive_s2s.causal_prosody import extract_causal_frames
        from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect
        from scripts import v6_delivery_probe as probe

        rng = np.random.default_rng(141)
        cfg = EncoderConfig(width=16, layers=2, heads=2)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2120)
            model = StreamingAffect(cfg).eval()
        calibration = {
            "temperature": 1.24,
            "bias": [0.1, 0, 0, 0.2, 0, -0.1, 0.3, 0],
            "listener_weight": 0.71,
        }
        classifier = {
            "mean": rng.normal(size=16),
            "scale": rng.uniform(0.65, 2.0, size=16),
            "temperature": np.asarray(0.75),
            "weights": rng.normal(size=(16, 5)),
            "bias": rng.normal(size=5),
        }
        pcm = rng.normal(scale=0.12, size=1280 * 7 + 124).astype(np.float32)
        raw = {
            "frames": extract_causal_frames(pcm[: 1280 * 7])[0],
            "ticks": np.array([7], dtype=np.int32),
        }
        expected = probe.probabilities(
            classifier, probe.features(probe.MODELS[-1], raw, (model, calibration))
        )[0]
        for k in (1, 2, 7):
            stream = AffectRuntime(model).stream()
            for i in range(0, 7, k):
                stream.push(pcm[1280 * i : 1280 * min(7, i + k)])
            before = len(stream.segments)
            actual = calls.posterior(stream, calibration, classifier)
            np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=0)
            self.assertEqual(len(stream.segments), before)

    def test_generation_uses_fresh_audio_and_keeps_the_frozen_text_template(self):
        audio = np.ones(2591, dtype=np.float32)
        status = SimpleNamespace(take=mock.Mock(return_value=("my_stream", "stream")))
        models = SimpleNamespace(
            gpt="model",
            estimate=lambda stm: self.assertEqual(stm, "my_stream"),
            source=status,
            requested="fg",
            randomized="x",
        )
        from scripts import v6_delivery_turn as single

        def do(wave, text, mode, estimate, banks, render, vocab, stops, model):
            self.assertIs(wave, audio)
            self.assertEqual(text, "Yes")
            self.assertEqual(model, "model")
            if mode in ("audio", "randomized", "hard"):
                estimate(wave)
            return {
                "text": "A reply.",
                "limited": False,
                "speakable": True,
                "generated_count": 4,
                "slots": 0 if mode == "text" else 8,
            }

        with mock.patch.object(single, "decide", side_effect=do):
            for mode in single.MODES:
                status.take.reset_mock()
                resources = calls.Resources(
                    models.gpt,
                    None,
                    None,
                    None,
                    {},
                    None if mode in ("text", "uniform") else status,
                    models.estimate,
                )
                answer = calls.complete(audio, " Yes ", mode, resources)
                self.assertEqual(answer["audio_tokens"], 0 if mode == "text" else 8)
                self.assertEqual(answer["control"], mode)
                if mode in ("text", "uniform"):
                    status.take.assert_not_called()
                    self.assertEqual(answer["tick_source"], "none")
                else:
                    status.take.assert_called_once_with(audio, "Yes")
                    self.assertEqual(answer["tick_source"], "stream")

    def test_oversized_input_is_rejected_before_generation(self):
        from scripts import v6_delivery_turn as single
        from scripts import v6_reply as reply

        model = mock.Mock()
        resources = calls.Resources(model, lambda **kw: [17] * 257, None, [], {}, None, None)
        with (
            mock.patch.object(single.data, "token_prompt", return_value=[17] * 257),
            self.assertRaises(reply.InvalidTurn),
        ):
            calls.complete(np.ones(1280, np.float32), "I", "text", resources)
        model.generate.assert_not_called()

    def test_workers_are_serial_and_release_the_model_on_cancellation(self):
        events = []
        agent_obj = SimpleNamespace(source="clock")

        @contextmanager
        def load(*args):
            events.append(("load", get_ident()))
            try:
                yield agent_obj
            finally:
                events.append(("release", get_ident()))

        def execute(wave, text, mode, resources):
            events.append(("generate", get_ident()))
            self.assertIs(resources, agent_obj)
            return {"text": "I see.", "control": mode, "speakable": True, "limited": False}

        request = SimpleNamespace(samples=np.ones(2591, np.float32), text="Yes", previous=None)
        args = calls.arguments(["--file", "example.wav"])
        with (
            mock.patch.object(calls, "session", side_effect=load),
            mock.patch.object(calls, "complete", side_effect=execute),
            calls.serving(args) as (agent, clock),
        ):
            self.assertEqual(clock, "clock")
            self.assertEqual(agent(request, lambda: True), "I see.")
            self.assertIsNone(agent(request, lambda: False))
            self.assertIsNone(agent(request, iter([True, True, False]).__next__))
            self.assertEqual(
                [m["status"] for m in agent.measurements], ["spoken_candidate", "revoked"]
            )
        self.assertEqual([k for k, _ in events], ["load", "generate", "generate", "release"])
        self.assertEqual(len({thread for _, thread in events}), 1)
        self.assertNotEqual(events[0][1], get_ident())


class Acceptance(TestCase):
    def test_all_pass_requires_every_fresh_voice(self):
        from scripts.v6_delivery_wire import compare

        a = np.tile(np.array([0.20001, 0.2, 0.2, 0.2, 0.19999]), (2, 1))
        both = ["stream", "stream"]
        self.assertTrue(compare(a, a, both, 0.0002)["pass"])
        self.assertFalse(compare(a, a, ["stream", "replay"], 0.0002)["pass"])
        b = a[:, ::-1].copy()
        self.assertFalse(compare(a, b, both, 0.0002)["pass"])
        self.assertEqual(compare(a, b, both, 0.0002)["argmax_changes"], 2)
        c = a.copy()
        c[0, :2] += (0.001, -0.001)
        self.assertFalse(compare(a, c, both, 0.0002)["pass"])
        for corrupt in (np.zeros_like(a), a[:1], a * np.nan):
            with self.assertRaises(ValueError):
                compare(a, corrupt, both, 0.0002)
