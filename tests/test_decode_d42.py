import json
import unittest
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import get_ident
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import soundfile as sf
import test_v6_attention_reply as stock

from scripts import decode_d42 as d42
from scripts import v6_attention_reply as app


def device():
    mx = Mock()
    mx.gpu = mx.default_device.return_value.type = "gpu"
    mx.metal.is_available.return_value = True
    mx.set_cache_limit.side_effect = [1234, d42.CACHE_BYTES]
    mx.get_active_memory.return_value = 12
    mx.get_cache_memory.return_value = 34
    mx.get_peak_memory.return_value = 56
    return mx


class Inputs(unittest.TestCase):
    def test_only_pinned_mono_float_pcm(self):
        pcm = np.linspace(-0.1, 0.1, 1281, dtype=np.float32)
        digest = app.pcm_sha256(pcm)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "fixture.wav"
            sf.write(path, pcm, 16000, subtype="FLOAT")
            d42.check_input(path, digest)
            with self.assertRaises(ValueError):
                d42.check_input(path, d42.SMOKE)
            for signal, rate in ((pcm, 8000), (np.stack([pcm, pcm], axis=1), 16000)):
                sf.write(path, signal, rate, subtype="FLOAT")
                with self.assertRaises(ValueError):
                    d42.check_input(path, digest)

    def test_no_text_or_neutral_route(self):
        for name in ("text", "neutral"):
            with self.assertRaisesRegex(ValueError, "audio conditioning"):
                d42.main(["--file", "unused", "--out", "unused", "--control", name])

    def test_requires_the_registered_delivery_mode(self):
        with self.assertRaisesRegex(ValueError, "complete"):
            d42.main(["--file", "unused", "--out", "unused", "--mode", "early"])

    def test_snapshot_requires_weights_tokenizer_revision_and_same_location(self):
        spec = {
            "weights": {"x.safetensors": "hash"}, "revision": "rev",
            "repository": "repo", "tokenizer": {"config.json": "file"},
        }
        qwen = SimpleNamespace(
            WEIGHTS=spec["weights"] | {"index.json": "index"},
            qd=SimpleNamespace(
                CFG={"revision": "rev", "model": "repo"}, vocabulary_pins=lambda: spec["tokenizer"]
            ),
            snapshot=lambda: Path("model"),
        )
        d42.check_snapshot(qwen, spec, Path("model"))
        for name in spec:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "snapshot"):
                d42.check_snapshot(qwen, spec | {name: None}, Path("model"))
        with self.assertRaisesRegex(ValueError, "snapshot"):
            d42.check_snapshot(qwen, spec, Path("alias"))

    def test_committed_reference_and_changed_cast_receipt(self):
        check, runtime, proof = d42.reference()
        self.assertEqual(runtime["venv_versions"]["mlx"], "0.33.0")
        self.assertEqual(check.report["tensors"], 335)
        self.assertEqual(check.report["bytes"], 1545692352)
        self.assertEqual(proof["cache_limit_bytes"], 64 * 1024**2)
        mx = device()
        sentinel = object()
        verify = Mock(return_value=(sentinel, dict(check.report)))
        self.assertIs(d42.load_checked(mx, check, verify, proof), sentinel)
        verify.assert_called_once_with(check.inventory, check.report["reference_pin"])
        mx.clear_cache.assert_called_once()
        self.assertEqual(proof["comparison"]["metal_peak_bytes"], 56)
        for key in ("reference_pin", "checkpoint", "bytes", "tensors", "checkpoint_layout"):
            verify.return_value = (sentinel, check.report | {key: None})
            with self.subTest(key=key), self.assertRaises(ValueError):
                d42.load_checked(mx, check, verify, {})


class Lifetime(unittest.TestCase):
    def test_no_cpu_fallback(self):
        mx = device()
        mx.default_device.return_value.type = "cpu"
        with self.assertRaisesRegex(RuntimeError, "Metal"), d42.capped(mx, {}):
            self.fail("unexpected admission")
        mx.set_cache_limit.assert_not_called()

    def test_restore_even_if_synchronization_fails(self):
        mx = device()
        mx.synchronize.side_effect = RuntimeError("barrier")
        with self.assertRaisesRegex(RuntimeError, "barrier"), d42.capped(mx, {}):
            pass
        self.assertEqual([c.args for c in mx.set_cache_limit.call_args_list], [(d42.CACHE_BYTES,), (1234,)])

    def test_restore_and_refuse_if_limit_was_changed(self):
        mx = device()
        mx.set_cache_limit.side_effect = [1234, 0]
        with self.assertRaisesRegex(RuntimeError, "cache limit changed"), d42.capped(mx, {}):
            pass
        mx.set_cache_limit.assert_called_with(1234)

    def run_stack(self, failure=None, replay=False):
        class Stack(stock.OfflineStack):
            def language(self, *, load_decoder):
                decoder = load_decoder("mlx")
                return (decoder, *super().language()[1:])

        stack = Stack()
        self.addCleanup(stack.doCleanups)
        stack.setUp()
        mx = device()
        proof = {}

        @contextmanager
        def context(backend):
            self.assertEqual(backend, "mlx")
            with d42.capped(mx, proof):
                stack.mark("capped")
                if failure == "load":
                    raise ValueError("load")
                try:
                    yield stack.decoder, proof
                finally:
                    stack.mark("drop")

        if failure == "voice":
            stack.voice.synthesize.side_effect = ValueError("voice")
        flags = ["--replay"] if replay else []
        args = stack.args("call", "--mode", "complete", *flags)
        if failure:
            with self.assertRaisesRegex(ValueError, failure):
                app.render_file(args, decoder_context=context)
            self.assertFalse((args.out / "reply.wav").exists())
        else:
            app.render_file(args, decoder_context=context)
            saved = json.loads((args.out / "model.json").read_bytes())
            self.assertEqual(saved["pins"]["loader"], proof)
            self.assertEqual(saved["requests"][0]["tick_source"], "replay" if replay else "stream")
            stack.clock.begin.assert_called_once()
            stack.clock.close.assert_called_once()
            stack.voice.synthesize.assert_called_once()
        self.assertTrue(proof["limit_restored"])
        mx.clear_cache.assert_called_once()
        mx.set_cache_limit.assert_called_with(1234)
        owners = {owner for _, owner in stack.thread_log}
        self.assertEqual(len(owners), 1)
        self.assertNotIn(get_ident(), owners)
        events = ["acquire", "capped"]
        if failure != "load":
            events.extend(["load", "stream", "close", "invalidate", "drop"])
        self.assertEqual([name for name, _ in stack.thread_log], events + ["release"])

    def test_stream(self):
        self.run_stack()

    def test_replay_still_recognizes(self):
        self.run_stack(replay=True)

    def test_load_failure(self):
        self.run_stack("load")

    def test_voice_failure(self):
        self.run_stack("voice")
