import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from reasoning_gap_adapter import GapAdapter
from reasoning_gap_online import Endpoint


def adapter(**options):
    stub = Endpoint("gamma_int8", 18, {})
    with (
        patch("reasoning_gap_adapter.checked"),
        patch.object(Endpoint, "from_dev", return_value=stub),
    ):
        gate = GapAdapter(**options)
    stub.delay = lambda _: 19
    return gate


class AdapterTests(unittest.TestCase):
    def test_exact_pcm_handoff_and_cancellation_at_deadline(self):
        packets = []

        def frontend(signal):
            packets.append(signal.copy())
            return np.zeros((4, 42), np.float32)

        model = adapter(frontend=frontend, vad=lambda x: float(x[0]))
        activity = [1] * 4 + [0] * 18 + [1] * 4 + [0] * 19
        trace = []
        for probability in activity:
            tick = model.next_tick
            trace.append(
                model.push(
                    np.full(512, probability, np.float32),
                    tick=tick,
                    hidden=np.zeros(320) if tick else None,
                )
            )
        np.testing.assert_array_equal(np.concatenate(packets), np.repeat(activity, 512))
        self.assertEqual(trace[10].wait_ms, 608)
        self.assertEqual(trace[10].deadline_ms, 736)
        self.assertEqual(trace[22].cancelled_ms, 736)
        self.assertEqual([v.release_ms for v in trace if v.release_ms], [1440])
        self.assertEqual(trace[-1].voice_end_ms, 832)

    def test_dropped_repeated_and_premature_ticks_fail_closed(self):
        model = adapter()
        pcm = np.zeros(512, np.float32)
        inputs = {"frames": np.zeros((4, 42)), "hidden": np.zeros(320), "tick": 1}
        with self.assertRaises(ValueError):
            model.push(pcm, probability=0, **inputs)
        model.push(pcm, probability=0)
        model.push(pcm, probability=0)
        with self.assertRaises(ValueError):
            model.push(pcm, probability=0)
        self.assertEqual(model.samples, 1024)
        model.push(pcm, probability=0, **inputs)
        with self.assertRaises(ValueError):
            model.push(pcm, probability=0, **inputs)

    def test_no_implicit_fallback_or_rescaling(self):
        model = adapter()
        with self.assertRaises(ValueError):
            model.push(np.zeros(512, np.int16), probability=0)
        with self.assertRaises(ValueError):
            model.push(np.zeros(512))
        with self.assertRaises(ValueError):
            model.push(np.zeros(511), probability=0)
        with self.assertRaises(ValueError):
            adapter(vad=lambda _: 0).push(np.zeros(512), probability=0)
