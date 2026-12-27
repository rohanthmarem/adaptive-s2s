from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import soundfile as sf

from scripts import v6_reply as reply


class EnglishTurnTest(TestCase):
    def test_full_asr_wave_and_complete_acoustic_ticks(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "spoken.wav"
            sf.write(path, np.linspace(-0.25, 0.25, 5300), 16000)
            x = reply.recording(path)
            self.assertEqual(len(x), 5300)
            with patch.object(reply, "recognize", return_value="hello") as recognize:
                self.assertEqual(reply.transcript(x, None), "hello")
                self.assertEqual(len(recognize.call_args.args[0]), 5300)
                self.assertEqual(reply.transcript(x, "  good morning  "), "good morning")
                self.assertEqual(recognize.call_count, 1)
            for signal, rate in (
                (np.zeros(5000), 16000),
                (x[:1000], 16000),
                (x, 8000),
                (np.stack([x, x], axis=1), 16000),
            ):
                sf.write(path, signal, rate)
                with self.assertRaises(ValueError):
                    reply.recording(path)

    def test_prompt_does_not_accept_protocol_markers_or_empty_recognition(self):
        for value in (
            "  ",
            "hi <|audio_pad|>",
            "ok <think>",
            "__PHASE6_AUDIO_SLOT__",
            "\n<|vision_start|>",
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                reply.transcript(np.zeros(1280), value)
        with patch.object(reply, "recognize", return_value="   "), self.assertRaises(ValueError):
            reply.transcript(np.zeros(1280), None)

    def test_no_unsafe_token_or_truncation_is_sent_to_the_voice(self):
        class Tokenizer:
            all_special_ids = (1, 2, 4)

            def decode(self, tokens, **kwargs):
                return (
                    {3: "I can help.", 4: "Control", 5: "<think>Unfinished", 6: "   "}.get(
                        tokens[0], ""
                    )
                    if tokens
                    else ""
                )

        vocab = Tokenizer()
        for tokens in ([4, 1], [3, 3], [5, 1], [6, 1], [1], [3, 1, 4]):
            self.assertFalse(reply.decode(vocab, tokens, [1, 2])["speakable"])
        self.assertTrue(reply.decode(vocab, [3, 2], [1, 2])["speakable"])

    def test_audio_zero_and_text_use_matching_language(self):
        import torch

        slots = torch.zeros(1, 2, 10)
        slots[0, :, -4] = torch.tensor([0.32, 0.4])
        slots[0, :, -3] = torch.tensor([0.32, 0.08])
        model = object()
        seen = []
        pad = reply.PLAN["frozen"]["audio_start_pad_end"][1]

        def render(**kwargs):
            seen.append(kwargs)
            return [1] + [pad] * kwargs["num_audio_tokens"] + [3]

        calls = [reply.prepare(render, "Hi", "Earlier", model, slots, mode) for mode in reply.MODES]
        self.assertTrue(torch.equal(calls[0][0], calls[1][0]))
        self.assertFalse(calls[0][1]["zero"])
        self.assertTrue(calls[1][1]["zero"])
        self.assertIsNone(calls[2][1]["bridge"])
        self.assertIsNone(calls[2][1]["slots"])
        self.assertEqual(calls[2][0].tolist(), [[1, 3]])
        self.assertEqual([c.pop("num_audio_tokens") for c in seen], [2, 2, 0])
        self.assertEqual(seen, [seen[0]] * 3)
        self.assertEqual(seen[0]["history"], [{"role": "assistant", "text": "Earlier"}])
        with self.assertRaises(ValueError):
            reply.prepare(render, "Hi", "Earlier", model, slots, "invalid")
        with self.assertRaises(ValueError):
            reply.prepare(lambda **kwargs: [pad] * 700, "Hi", "Earlier", model, slots, "audio")

    def test_audio_written_once_and_no_synthesis_on_incomplete_generations(self):
        import json

        from scripts import v6_recorded_ko as speech

        with TemporaryDirectory() as d:
            folder = Path(d)
            wav = folder / "in.wav"
            sf.write(wav, np.linspace(-0.5, 0.5, 5050), 16000)
            fake = {"text": "OK", "limited": False, "speakable": True}
            with (
                patch.object(reply, "respond", return_value=fake) as respond,
                patch.object(speech, "voice") as voice,
            ):
                voice.return_value.synthesize.return_value = np.linspace(-0.1, 0.1, 1024)
                output = folder / "spoken"
                result = reply.run(wav, output, "Previous", "Transcript")
                self.assertEqual(sf.info(output / "reply.wav").frames, 1024)
                self.assertEqual(json.loads((output / "reply.json").read_text()), result)
                self.assertEqual(result["ignored_tail_samples"], 5050 % 1280)
                with self.assertRaises(FileExistsError):
                    reply.run(wav, output, "Previous", "Transcript")
                self.assertEqual(respond.call_count, 1)
                respond.return_value = {"speakable": False, "text": "unfinished", "limited": True}
                reply.run(wav, folder / "incomplete", given="Transcript")
                self.assertFalse((folder / "incomplete/reply.wav").exists())
                self.assertTrue((folder / "incomplete/reply.json").exists())
                self.assertEqual(voice.call_count, 1)

    def test_changed_bridge_is_rejected_before_loading_tensors(self):
        with TemporaryDirectory() as d:
            folder = Path(d)
            path = folder / "paired.pt"
            path.write_bytes(b"first")
            lock = {
                "study": "mechanism",
                "plan": "sha",
                "inputs": "sha",
                "arms": {"paired": {}},
                "job": "x",
                "outputs": {"paired.pt": reply.ps.digest(path)},
            }
            with (
                patch.object(reply.runner, "result", return_value=folder),
                patch.object(reply.ps, "committed", return_value="sha"),
            ):
                self.assertEqual(reply.bridge_path("mechanism", "paired", lock), path)
                path.write_bytes(b"later")
                with self.assertRaises(ValueError):
                    reply.bridge_path("mechanism", "paired", lock)
                with self.assertRaises(ValueError):
                    reply.bridge_path("capacity", "paired", lock)
