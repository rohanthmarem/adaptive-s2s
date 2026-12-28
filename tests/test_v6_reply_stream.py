import unittest
from types import SimpleNamespace

import numpy as np
import torch

from scripts import v6_reply_stream as stream


class Toy(torch.nn.Module):
    def encode(self, x, state):
        hidden = x.reshape(1, -1, 4, x.shape[-1]).mean(dim=2)
        return hidden.cumsum(dim=1) + (0 if state is None else state), (
            0 if state is None else state
        ) + hidden.sum(dim=1, keepdim=True)


class StreamingInputs(unittest.TestCase):
    def setUp(self):
        self.samples = (
            np.random.default_rng(8421).normal(0, 0.02, 1280 * 11 + 320).astype(np.float32)
        )

    def test_group_clock_final_partial_and_unfinished_audio(self):
        runtime = stream.Runtime(Toy().eval())
        value = stream.group(runtime, self.samples, 42)
        self.assertEqual(tuple(value.shape), (1, 3, 46))
        np.testing.assert_allclose(
            value.numpy()[0, :, 42:44], [[0.32, 0.32], [0.64, 0.32], [0.88, 0.24]], rtol=1e-6
        )
        self.samples[-320:] = 0.9
        torch.testing.assert_close(value, stream.group(runtime, self.samples, 42))

    def test_clock_construction_rejects_missing_nonfinite_or_wrong_width(self):
        ticks = SimpleNamespace(
            hidden=torch.zeros(5, 7), energy=torch.zeros(5), quality=torch.zeros(5)
        )
        for samples, width in ((4 * 1280, 7), (5 * 1280, 8), (0, 7)):
            with self.assertRaises(ValueError):
                stream.slots(ticks, samples, width)
        ticks.energy[2] = float("inf")
        with self.assertRaises(ValueError):
            stream.slots(ticks, 5 * 1280, 7)

    def test_guard_rejects_altered_slot_or_prompt(self):
        expected = np.zeros((4, 46), np.float32)
        expected[:3] = 1
        actual = torch.ones(1, 3, 46)
        self.assertEqual(stream.aligned(actual, expected), 0.0)
        for index in [0, 42]:
            expected[1, index] += 0.2
            with self.assertRaises(ValueError):
                stream.aligned(actual, expected)
            expected[1, index] = 1
        expected[3, 1] = 1
        with self.assertRaises(ValueError):
            stream.aligned(actual, expected)

    def test_prompt_must_equal_frozen_training_tokens(self):
        pad = stream.reply.PLAN["frozen"]["pad"]
        ids = [1, 2, 3]
        result = stream.prompt_ids(ids, np.array([1, 2, 3, pad]))
        self.assertEqual(result.tolist(), [ids])
        for original in ([1, 3, 2], [1, pad, 2, 3], [1, 2, 3, 4]):
            with self.assertRaises(ValueError):
                stream.prompt_ids(ids, np.array(original))

    def test_no_state_crosses_recordings(self):
        runtime = stream.Runtime(Toy().eval())
        original = stream.group(runtime, self.samples, 42)
        stream.group(runtime, -self.samples[:1280], 42)
        repeated = stream.group(runtime, self.samples, 42)
        torch.testing.assert_close(original, repeated, rtol=0, atol=0)

    def test_non_speech_and_short_clips_fail_closed(self):
        for samples in (np.zeros(1280, np.float32), self.samples[:1279]):
            with self.assertRaises(ValueError):
                stream.group(stream.Runtime(Toy().eval()), samples, 42)


class Call(unittest.TestCase):
    def test_no_implicit_model_or_recording(self):
        import contextlib
        import io

        from scripts import v6_reply_stream_call as call

        with contextlib.redirect_stderr(io.StringIO()):
            for args in (
                ["--mic"],
                ["--mic", "--encoder", "small", "--out", "unwanted"],
                ["--file", "a.wav", "--encoder", "ordered", "--control", "text", "--replay"],
                ["--mic", "--encoder", "wrong"],
            ):
                with self.assertRaises(SystemExit):
                    call.arguments(args)
        args = call.arguments(["--encoder", "ordered", "--file", "audio.wav"])
        self.assertEqual((args.backend, args.control, args.asr), ("mlx", "audio", "stream"))
        self.assertFalse(args.replay)

    def test_revoked_and_closed_sessions(self):
        from unittest.mock import Mock

        from scripts import v6_reply_stream_call as call

        responder = call.Responder.__new__(call.Responder)
        responder.close()
        with self.assertRaises(RuntimeError):
            responder(np.ones(1280, np.float32), "hello", None)
        worker = Mock()
        agent = call.voice.VoiceReplies(worker, responder, None)
        self.assertIsNone(agent(None, lambda: False))
        worker.submit.assert_not_called()

    def test_unchanged_current_tokens_with_earlier_spoken_words_only(self):
        from unittest.mock import Mock, patch

        from scripts import v6_reply_stream_call as call

        responder = call.Responder.__new__(call.Responder)
        responder.model = object()
        responder.weights = SimpleNamespace(name="small", bridge=object(), digest="0" * 64, width=4)
        responder.backend = "mlx"
        responder.control = "disabled"
        output = Mock()
        output.bridge_ticks.return_value = SimpleNamespace(
            hidden=torch.ones(5, 4), energy=torch.ones(5), quality=torch.ones(5)
        )
        responder.source = Mock()
        responder.source.take.return_value = output, "stream"
        marker = stream.reply.PLAN["frozen"]["audio_start_pad_end"][1]
        responder.render = Mock(return_value=[1, marker, marker, 4])
        responder.stops = [3]
        responder.vocab = Mock(all_special_ids=[])
        responder.vocab.decode.return_value = "Good morning."
        wave = np.ones(6400, np.float32)
        with patch.object(stream.reply, "generate", return_value=([9, 3], {})) as generate:
            result = responder(wave, "Good day.", "How are you?")
        responder.render.assert_called_once_with(
            system_prompt=stream.reply.SYSTEM,
            history=[{"role": "assistant", "text": "How are you?"}],
            user_text="Good day.",
            num_audio_tokens=2,
        )
        self.assertIs(generate.call_args.args[2]["bridge"], responder.weights.bridge)
        self.assertEqual(result["tick_source"], "stream")
        self.assertEqual(result["audio_tokens"], 2)
        self.assertEqual(result["text"], "Good morning.")


class InterruptionASR(unittest.TestCase):
    def test_recognizer_is_optional_and_defaults_to_whisper(self):
        from scripts import v6_reply_stream_call as call

        opts = ["--file", "input.wav", "--encoder", "small"]
        self.assertEqual(call.arguments(opts).fallback, "whisper")
        for fallback in ("single", "bounded", "moonshine"):
            args = call.arguments(opts + ["--fallback", fallback])
            self.assertEqual((args.asr, args.fallback), ("stream", fallback))

    def test_cancel_revokes_pending_and_running_replies_once(self):
        from unittest.mock import Mock

        from scripts import v6_reply_stream_call as call

        worker = Mock()
        agent = call.InterruptibleReplies(worker, Mock(), None)
        turn = SimpleNamespace(samples=np.ones(3840, np.float32), text="hello", previous=None)

        def dispatch(fn, *args):
            agent.invalidate()
            return SimpleNamespace(result=lambda: fn(*args))

        worker.submit.side_effect = dispatch
        self.assertIsNone(agent(turn, lambda: True))
        agent.complete.assert_not_called()
        worker.submit.side_effect = lambda fn, *args: SimpleNamespace(result=lambda: fn(*args))

        def cancel(*args):
            agent.invalidate()
            return {"control": "audio", "text": "too late", "speakable": True}

        agent.complete.side_effect = cancel
        self.assertIsNone(agent(turn, lambda: True))
        self.assertEqual(agent.measurements[-1]["status"], "revoked")
        agent.complete.side_effect = None
        agent.complete.return_value = {"control": "audio", "text": "new turn", "speakable": True}
        self.assertEqual(agent(turn, lambda: True), "new turn")
        self.assertEqual(agent.measurements[-1]["status"], "spoken_candidate")
