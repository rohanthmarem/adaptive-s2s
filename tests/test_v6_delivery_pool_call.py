import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from scripts import v6_delivery_pool_call as app


class FeatureSource(unittest.TestCase):
    def test_streaming_uses_entire_prefix_once_without_label_head(self):
        sample = torch.tensor([[[1.0, 4.0], [4.0, 3.0], [7.0, 2.0]]])
        classifier = {
            "bias": np.zeros(5),
            "scale": np.ones(4),
            "mean": np.zeros(4),
            "temperature": np.array(1.0),
            "weights": np.eye(4, 5),
        }

        class Net:
            def pool(self, x, valid):
                torch.testing.assert_close(x, sample)
                torch.testing.assert_close(valid, torch.tensor([[True, True, True]]))
                return torch.cat((x.mean(1), x.std(1)), dim=-1)

        stream = SimpleNamespace(
            segments=list(sample.split([1, 2], 1)), runtime=SimpleNamespace(model=Net())
        )
        expected = np.exp([4, 3, 3, 1, 0])
        np.testing.assert_allclose(
            app.estimate(stream, classifier), expected / expected.sum(), atol=1e-7
        )
        stream.segments = []
        with self.assertRaises(ValueError):
            app.estimate(stream, classifier)

    def test_parser_limits_inputs_and_frozen_control(self):
        a = app.arguments(["--mic"])
        self.assertEqual(a.mode, "hard")
        self.assertFalse(a.replay)
        self.assertEqual(a.encoder, "continued.all.32677")
        b = app.arguments(["--file", "a.wav", "--encoder", "mixed.grown.32677", "--replay"])
        self.assertTrue(b.replay)
        with self.assertRaises(SystemExit):
            app.arguments(["--mic", "--mode", "text"])
        with self.assertRaises(SystemExit):
            app.arguments(["--mic", "--out", "logs"])
        with self.assertRaises(SystemExit):
            app.arguments(["--mic", "--encoder", "pitch_level_clock"])

    def test_scoped_classifier_and_identity(self):
        with (
            patch.object(app.pool, "need_trained", return_value={"x.pooled": {"sha256": "abc"}}),
            patch.object(app.pool, "classifier", return_value={"mock": 1}) as fitted,
        ):
            result, fingerprint = app.readout("x")
        self.assertEqual(fingerprint, "abc")
        self.assertEqual(result, {"mock": 1})
        self.assertEqual(fitted.call_args.args[0], "x.pooled")

    def test_stream_bootstrap_respects_replay_and_shuts_down_in_owner(self):
        import threading
        from contextlib import contextmanager

        record = []

        @contextmanager
        def session(args):
            record.append(threading.current_thread())
            try:
                yield SimpleNamespace(source="ticks")
            finally:
                record.append(threading.current_thread())

        args = app.arguments(["--mic"])
        with (
            patch.object(app.call, "session", session),
            patch.object(app, "readout", return_value=({}, "tag")),
            patch.object(app.call, "complete", return_value={"text": "ok"}) as complete,
        ):
            for replay in [False, True]:
                args.replay = replay
                with app.serving(args) as (agent, source):
                    self.assertEqual(source, None if replay else "ticks")
                    self.assertEqual(agent.complete(None, "hello", [])["readout_sha"], "tag")
                self.assertEqual(complete.call_args.args[2], "hard")
                self.assertIsNot(record[-1], threading.current_thread())
                self.assertIs(record[-2], record[-1])
