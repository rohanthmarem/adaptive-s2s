import hashlib
import json
import os
import sys
import unittest
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import get_ident
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

import adaptive_s2s
import inkling_duplex
import scripts
from scripts import v6_attention_reply as app
from scripts.v6_tone_generate import TokenEvent


class Controls(unittest.TestCase):
    def test_isolated_recording_only(self):
        base = ["--file", "sample.wav", "--out", "new"]
        args = app.options(base)
        self.assertEqual((args.control, args.mode, args.asr), ("audio", "early", "stream"))
        for flags in (
            [],
            base[:2],
            base + ["--mic"],
            base + ["--control", "mix"],
            base + ["--mode", "call"],
            base + ["--arm", "shuffled"],
            base + ["--replay", "--control", "text"],
            base + ["--replay", "--control", "neutral"],
        ):
            with self.subTest(flags=flags), self.assertRaises(SystemExit):
                app.options(flags)

    def test_codes_are_discrete_and_text_is_a_bypass(self):
        self.assertIsNone(app.hard_cue("text", None))
        self.assertEqual(app.hard_cue("neutral", 0), 0)
        for code in range(4):
            self.assertEqual(app.hard_cue("audio", np.int64(code)), code)
        for cue in (None, False, np.bool_(True), -1, 4, 1.0, [1], np.eye(4)[0], np.array(1)):
            with self.subTest(cue=cue), self.assertRaises(ValueError):
                app.hard_cue("audio", cue)
        for control, cue in (("text", 0), ("neutral", 2), ("neutral", None), ("mix", 1)):
            with self.subTest(control=control), self.assertRaises(ValueError):
                app.hard_cue(control, cue)

    def test_precision_must_be_explicit_before_import_and_at_launch(self):
        with patch.dict(os.environ), patch.dict(sys.modules):
            for name in ("mlx", "mlx.core", "mlx.nn", "mlx_lm"):
                sys.modules.pop(name, None)
            os.environ["MLX_ENABLE_TF32"] = "0"
            with patch.object(app, "PRECISION", None), self.assertRaises(RuntimeError):
                app.fresh_process()
            with patch.object(app, "PRECISION", "0"):
                app.fresh_process()
                with patch.dict(sys.modules, {"mlx.core": Mock()}), self.assertRaises(RuntimeError):
                    app.fresh_process()
                for value in ("1", "", "false"):
                    os.environ["MLX_ENABLE_TF32"] = value
                    with self.assertRaises(RuntimeError):
                        app.fresh_process()
                del os.environ["MLX_ENABLE_TF32"]
                with self.assertRaises(RuntimeError):
                    app.fresh_process()

    def test_refuses_existing_or_sealed_paths_before_preflight(self):
        with (
            TemporaryDirectory() as td,
            patch.object(app, "fresh_process"),
            patch.object(app, "ROOT", Path(td)),
        ):
            root = Path(td)
            sample = root / "sample.wav"
            sample.touch()
            link = root / "dangling"
            link.symlink_to(root / "missing")
            sealed = app.ROOT / app.parity.job.WORK / "runs" / "unused" / "private"
            cases = ((root, FileExistsError), (link, FileExistsError), (sealed, ValueError))
            for path, error in cases:
                with self.subTest(path=path), self.assertRaises(error):
                    app.main(["--file", str(sample), "--out", str(path)])

    def test_refuses_rebound_checkpoint_and_changed_sources(self):
        auth = Mock()
        auth.receipt = {"source": {}}
        identity = {"predictions": app.PREDICTIONS, "checkpoint": app.CHECKPOINT}
        with patch.object(app.parity, "_authority", return_value=auth), patch.object(
            app, "committed", return_value="changed"
        ):
            for field in identity:
                auth.identity.return_value = identity | {field: "replaced"}
                with self.assertRaisesRegex(ValueError, "frozen"):
                    app.authority()
            auth.identity.return_value = identity
            with self.assertRaisesRegex(ValueError, "source"):
                app.authority()

    def test_uses_committed_assets_under_the_isolated_speech_home(self):
        args = app.options(["--file", "turn.wav", "--out", "new"])
        record = {"synthesis": {"voices": "voice-digest"}}
        call = Mock()
        call.calls.RUNTIME = app.ROOT / "runtime.json"
        with TemporaryDirectory() as td:
            call.calls.speech_environment.side_effect = lambda: patch.dict(os.environ, HOME=td)
            call.calls.KOKORO = Path(td)
            cache = SimpleNamespace(CACHE=Path(td) / ".cache/adaptive-s2s/kokoro")
            with (
                patch.object(adaptive_s2s, "tts", cache, create=True),
                patch.object(scripts, "v6_audio_call", call, create=True),
                patch.object(app.parity, "_committed", return_value=json.dumps(record).encode()),
            ):
                loaded, pins = app.speech_assets(args)
                self.assertEqual(loaded, record)
                self.assertEqual(pins["synthesis"], record["synthesis"])
                self.assertIn("wf_readout_fit", pins["listener"])
                call.verify_assets.assert_called_once_with(args, record)
                call.verify_assets.side_effect = ValueError("asset mismatch")
                with self.assertRaisesRegex(ValueError, "asset mismatch"):
                    app.speech_assets(args)
                (Path(td) / "contour.json").touch()
                with self.assertRaisesRegex(ValueError, "Accelerate"):
                    app.speech_assets(args)

    def test_context_uses_authenticated_state_and_checked_decoder_in_order(self):
        phases = []
        config = {"config.json": "config"}
        raw = json.dumps({
            "stops": app.parity.STOPS, "cap": 192, "tokenizer": config, "pins": {"plan": "locked"}
        }).encode()
        baseline = json.dumps({"files": {"inputs": app.parity._sha(raw)}}).encode()
        auth = Mock()
        auth.receipt = {"plan": "auth", "baseline": app.parity._sha(baseline)}
        auth.header = {"tokenizer": config}
        auth.identity.return_value = {"checkpoint": app.CHECKPOINT}
        plan = {"backbone": "qwen", "labels": app.TONE_LABELS, "dev": {"cap": 192}}
        data = SimpleNamespace(
            INPUTS="inputs", PLAN="plan", CFG={"pins": {"design": "locked"}, "backbone": "qwen"},
            census=SimpleNamespace(DESIGN="design", CFG={"system": "test"}),
        )
        assets = Mock(FROZEN="qwen")
        assets.qd.vocabulary_pins.return_value = config
        assets.tokenizer.return_value = (SimpleNamespace(args=["vocab"]), None, app.parity.STOPS)
        apple = Mock()
        apple.require_precision.side_effect = lambda: phases.append("precision")
        apple.AttentionGenerator.side_effect = lambda *a, **k: phases.append("context") or "generator"
        reply = Mock()
        reply.load_decoder.side_effect = lambda backend: phases.append(backend) or "decoder"
        with (
            patch.object(app, "authority", return_value=auth),
            patch.object(app, "committed", return_value="locked"),
            patch.object(app.parity, "_verified", return_value=json.dumps(plan)),
            patch.object(
                app.parity, "_committed", side_effect={"prior": baseline, "inputs": raw}.get
            ),
            patch.object(
                app.parity, "load_state", side_effect=lambda *a, **k: phases.append("state") or "state"
            ) as load,
            patch.object(inkling_duplex, "tone_attention_apple", apple, create=True),
            patch.multiple(
                scripts, create=True,
                run_v6_tone=SimpleNamespace(PRED="prior"),
                v6_reply=reply, v6_reply_data=assets, v6_tone_data=data,
                v6_turn_reply=SimpleNamespace(WEIGHTS={}),
            ),
        ):
            self.assertEqual(app.language()[0], "generator")
            self.assertEqual(phases, ["precision", "mlx", "state", "context"])
            load.assert_called_once_with("context", expected=app.CHECKPOINT)
            apple.AttentionGenerator.assert_called_once_with("decoder", "state", mode="context")
            assets.tokenizer.return_value = (None, None, [0])
            with self.assertRaisesRegex(ValueError, "stop"):
                app.language()
            reply.load_decoder.assert_called_once_with("mlx")


class OfflineStack(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.pcm = np.linspace(-0.1, 0.1, 2573, dtype=np.float32)
        self.thread_log = []
        self.ids = [1, 2, 248046]
        self.clock = Mock()
        self.clock.begin.return_value.finish.return_value = SimpleNamespace(
            status="ok", speech=SimpleNamespace(text="private input")
        )
        self.reader = Mock()
        self.reader.finish.return_value = np.array([[2, 0, 0, 0, 1, 0, 0, 0]], np.float32)
        self.listen = Mock()
        self.listen.return_value.stream.return_value = self.reader
        self.voice = Mock()
        self.chunk = np.array([0.1, -0.2, 0.5], np.float32)
        self.voice.synthesize.return_value = self.chunk
        self.decoder = Mock()
        self.decoder.stream.side_effect = self.stream
        self.decoder.invalidate.side_effect = lambda: self.mark("invalidate")
        self.render = Mock(return_value=[12, 13])
        self.vocab = Mock(all_special_ids=[248044, 248046, 248077])
        pieces = {1: "I can help.", 2: " Let us begin.", 3: " Another word"}
        self.vocab.decode.side_effect = lambda ids, **kwargs: "".join(pieces[k] for k in ids)
        self.decoder_pins = {"checkpoint": app.CHECKPOINT}
        self.enterContext(patch.dict(sys.modules, {
            "decode_live_asr_gamma.pipeline": SimpleNamespace(
                StreamingASR=SimpleNamespace(load=lambda **kwargs: self.clock)
            ),
            "inkling_duplex.speech": SimpleNamespace(
                KokoroOnnxVoice=lambda **kwargs: self.voice, OUTPUT_RATE=24000
            ),
        }))
        self.enterContext(patch.multiple(
            scripts, create=True,
            v6_reply_stream=SimpleNamespace(lease=self.lease),
            v6_call=SimpleNamespace(speech_environment=nullcontext),
            v6_audio_call=SimpleNamespace(streams=lambda args, record: {}),
            v6_reply=SimpleNamespace(recording=lambda path: self.pcm),
        ))
        self.enterContext(patch.multiple(
            app, fresh_process=Mock(), committed=lambda p: "pinned",
            speech_assets=lambda args: ({}, {"runtime": "checked"}), language=self.language,
        ))
        self.enterContext(patch.object(app.tone.listen, "load", self.listen))

    def mark(self, stage):
        self.thread_log.append((stage, get_ident()))

    @contextmanager
    def lease(self, backend):
        self.assertEqual(backend, "mlx")
        self.mark("acquire")
        try:
            yield
        finally:
            self.mark("release")

    def language(self):
        self.mark("load")
        return self.decoder, self.render, self.vocab, app.parity.STOPS, "system", self.decoder_pins

    @contextmanager
    def stream(self, prompt, cue, stops, cap):
        self.mark("stream")
        try:
            yield self.events(stops)
        finally:
            self.mark("close")

    def events(self, stops):
        for i, token in enumerate(self.ids):
            stop = token in stops
            reason = "stop" if stop else "length" if i == len(self.ids) - 1 else None
            yield TokenEvent(token, i, stop, reason, 0.01, 0.05 + i, 0.02 + i, 0.01)

    def args(self, name, *flags):
        return app.options(["--file", "private.wav", "--out", str(self.root / name), *flags])

    def test_stream_and_replay_match_and_close_on_the_owning_thread(self):
        args = self.args("stream")
        result = app.render_file(args)
        self.assertEqual([k for k, _ in self.thread_log], [
            "acquire", "load", "stream", "close", "invalidate", "release"
        ])
        owner = {t for _, t in self.thread_log}
        self.assertEqual(len(owner), 1)
        self.assertNotIn(get_ident(), owner)
        self.listen.assert_called_once_with("gated")
        self.decoder.stream.assert_called_once_with([12, 13], 3, app.parity.STOPS, 192)
        self.render.assert_called_once_with(
            system_prompt="system", history=[], user_text="private input", num_audio_tokens=0
        )
        self.assertEqual(self.reader.push.call_count, 2)
        np.testing.assert_array_equal(self.reader.finish.call_args.args[0], self.pcm[2560:])
        self.clock.close.assert_called_once()
        self.assertEqual(result["pins"]["attention"], self.decoder_pins)
        self.assertEqual({p.name for p in args.out.iterdir()}, {"model.json", "reply.wav"})
        saved = (args.out / "model.json").read_text()
        self.assertNotIn("private", saved)
        self.assertNotIn("I can help", saved)
        self.assertEqual(json.loads(saved), result)
        wave, rate = sf.read(args.out / "reply.wav", dtype="float32")
        np.testing.assert_array_equal(wave, np.tile(self.chunk, 2))
        self.assertEqual(rate, 24000)
        self.assertEqual(result["audio"]["pcm_sha256"], hashlib.sha256(wave).hexdigest())
        row = result["requests"][0]
        self.assertEqual(row["input_pcm_sha256"], hashlib.sha256(self.pcm).hexdigest())
        self.assertEqual(row["token_sha256"], hashlib.sha256(np.array(self.ids, "<i8")).hexdigest())
        self.assertEqual(row["prompt_sha256"], hashlib.sha256(np.array([12, 13], "<i8")).hexdigest())
        self.assertEqual(row["tick_source"], "stream")
        self.assertEqual(row["code"], 3)
        self.assertEqual(row["decoder_active_s"], 2.02)
        self.assertEqual(row["decoder_elapsed_s"], 2.05)
        self.assertEqual(result["timing"]["timing"]["blocks"], 3)
        replay = app.render_file(self.args("replay", "--replay"))
        other = replay["requests"][0]
        self.assertEqual(other["tick_source"], "replay")
        self.assertEqual(self.reader.push.call_count, 3)
        for key in ("code", "speech_sha256", "token_sha256", "input_pcm_sha256", "prompt_sha256"):
            self.assertEqual(row[key], other[key])
        self.assertEqual(result["audio"], replay["audio"])
        with self.assertRaises(FileExistsError):
            app.render_file(args)
        self.assertEqual((args.out / "model.json").read_text(), saved)

    def test_bypasses_listener_for_both_controls(self):
        for control, cue, mode in (("neutral", 0, "delayed"), ("text", None, "complete")):
            result = app.render_file(self.args(control, "--control", control, "--mode", mode))
            self.assertEqual(self.decoder.stream.call_args.args[1], cue)
            self.assertEqual(result["requests"][0]["code"], cue)
            self.assertEqual(result["cue"], "bypass" if cue is None else "hard")
            self.assertIsNone(result["encoder"])
        self.listen.assert_not_called()

    def test_partial_speech_never_published(self):
        for token, status in ((248077, "blocked"), (3, "incomplete")):
            args = self.args(status)
            self.ids = [1, 2, token]
            with self.assertRaises(SystemExit):
                app.render_file(args)
            self.assertEqual([p.name for p in args.out.iterdir()], ["model.json"])
            result = json.loads((args.out / "model.json").read_text())
            self.assertEqual(result["requests"][0]["status"], status)
            self.assertGreater(result["timing"]["samples"], 0)
            self.assertIsNone(result["audio"])

    def test_synthesis_error_releases_worker_and_retains_only_error_type(self):
        args = self.args("failure")
        self.voice.synthesize.side_effect = RuntimeError("private diagnostic")
        with self.assertRaisesRegex(RuntimeError, "private diagnostic"):
            app.render_file(args)
        self.assertEqual(self.thread_log[-1][0], "release")
        self.clock.close.assert_called_once()
        self.decoder.invalidate.assert_called_once()
        self.assertFalse((args.out / "reply.wav").exists())
        raw = (args.out / "model.json").read_text()
        self.assertEqual(json.loads(raw)["error"], "RuntimeError")
        self.assertNotIn("private", raw)

    def test_failed_asr_never_calls_decoder_or_publishes_audio(self):
        args = self.args("declined")
        self.clock.begin.return_value.finish.return_value = SimpleNamespace(
            status="declined", speech=None
        )
        with self.assertRaisesRegex(ValueError, "recognition"):
            app.render_file(args)
        self.decoder.stream.assert_not_called()
        self.voice.synthesize.assert_not_called()
        self.clock.close.assert_called_once()
        self.assertFalse((args.out / "reply.wav").exists())
        self.assertEqual(json.loads((args.out / "model.json").read_text())["requests"], [])
