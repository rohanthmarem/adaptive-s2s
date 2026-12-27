import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from reasoning_gap_callback import (
    COMPONENTS,
    GATES,
    Overlap,
    compare_prefix,
    costs,
    ticks_ready,
)
from reasoning_gap_data import ACTIONS
from reasoning_gap_trigger import FIRST


class CounterGraph:
    def get_inputs(self):
        return [
            SimpleNamespace(name="frames", shape=[1, 4, 42]),
            SimpleNamespace(name="keys", shape=[1, 1, "history", 1]),
        ]

    def get_outputs(self):
        return [SimpleNamespace(name="hidden"), SimpleNamespace(name="new_keys")]

    def run(self, _, feeds):
        assert feeds["frames"].dtype == np.float32
        items = np.concatenate((feeds["keys"].reshape(-1), feeds["frames"][0, 0, :1]))
        return np.full(320, items.sum(), np.float32), items.reshape(1, 1, -1, 1)


class CallbackTests(unittest.TestCase):
    def test_complete_packet_clock_and_history_rotation(self):
        model = Overlap(CounterGraph())
        states = []
        for packet in range(1, 251):
            if ticks_ready(packet) > model.count:
                states.append(model.step(np.ones((4, 42), np.float16))[0])
            self.assertLessEqual(model.count * 1280, packet * 512)
            self.assertGreater((model.count + 1) * 1280, packet * 512)
        np.testing.assert_array_equal(
            states, list(range(1, 33)) + list(range(17, 49)) * 2 + list(range(17, 21))
        )
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            model.step(np.ones((3, 42)))

    def test_only_eligible_callbacks_contribute_to_chain_timing(self):
        clocks = np.full((5, len(COMPONENTS)), 1_000_000, dtype=np.int64)
        candidates = np.array([False, True, False, False, True])
        result = costs(clocks, candidates)["policies"]
        self.assertEqual(set(result), set(GATES))
        for key, n in [
            ("fixed", 2),
            ("vad", 2),
            ("raw", 3),
            ("gamma_int8", 4),
            ("packed_gamma_int8_cue", 4),
        ]:
            self.assertEqual(result[key]["sum_relevant"]["mean_ms"], n)
            self.assertEqual(result[key]["gate_candidate"]["n"], 2)

    def test_exact_prefix_no_pending_post_cutoff_releases(self):
        inputs = {
            "stops": np.array([10, 86, 2040, 2060]),
            "limits": np.array([8, 20, 19, 35]),
        }
        predicted = ({"fixed": np.tile(ACTIONS, (4, 1))}, {})
        mask = np.zeros(2048, bool)
        mask[inputs["stops"][:3] + FIRST - 1] = True
        trace = {"fixed": ([19, 19, 19], [105 * 32])}
        self.assertEqual(
            compare_prefix(inputs, predicted, trace, 0, mask), {"fixed": 1}
        )
        trace["fixed"][1].append(2059 * 32)
        with self.assertRaises(AssertionError):
            compare_prefix(inputs, predicted, trace, 0, mask)
