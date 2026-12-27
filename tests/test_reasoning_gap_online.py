import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from reasoning_gap_data import CLOCK, TICK
from reasoning_gap_features import raw_features, states, vad_features
from reasoning_gap_model import WEIGHTS, blocks, choose, predict
from reasoning_gap_online import Endpoint
from reasoning_gap_replay import schedule
from reasoning_gap_trigger import track


class EndpointTests(unittest.TestCase):
    def test_untrimmed_online_actions_equal_matrix_with_bounded_history(self):
        rng = np.random.default_rng(412)
        p = [1] * 4 + [0] * 8
        for _ in range(30):
            p.extend([0.73] * int(rng.integers(4, 320)))
            p.extend([0.2] * int(rng.integers(0, 110)))
        p = np.array(p, np.float32).tolist()
        n = len(p) * CLOCK // TICK
        raw = rng.normal(size=(4 * n, 42)).astype(np.float16)
        hidden = rng.normal(size=(n, 320)).astype(np.float16)
        events, limits, active = track(p)
        ticks = np.array([e.tick for e in events])
        data = {
            "vad": vad_features(p, active, events),
            "raw": raw_features(raw, ticks),
            "small": states(hidden, ticks, "small")["small"],
        }
        cue_weights = rng.normal(size=(321, 1))
        cue = predict((data["small"],), cue_weights)
        x = blocks(data, "small_cue", cue)
        models = {
            "cue": cue_weights,
            "small_cue": rng.normal(size=(sum(b.shape[1] for b in x) + 1, 26)),
        }
        selection = 13
        waits = choose(predict(x, models["small_cue"]), [WEIGHTS[selection]])
        wall = schedule(np.array([e.stop for e in events]), np.array(limits), waits)
        gate = Endpoint("small_cue", selection, models)
        emitted, choices = [], []
        for i, value in enumerate(p, 1):
            count = i * CLOCK // TICK
            tick = None
            if count > (i - 1) * CLOCK // TICK:
                tick = raw[4 * count - 4 : 4 * count], hidden[count - 1]
            decision = gate.step(value, tick)
            if gate.last_choice is not None:
                choices.append(gate.last_choice)
            if decision is not None:
                emitted.append(decision)
        self.assertEqual(choices, waits[:, 0].tolist())
        self.assertEqual(emitted, (wall[wall > 0] // 1000).tolist())
        self.assertLessEqual(len(gate.ticks), 9)
        self.assertLessEqual(len(gate.recent), 263)

    def test_early_or_missing_tick_fails(self):
        gate = Endpoint("raw", 0, {})
        with self.assertRaisesRegex(ValueError, "feature clock"):
            gate.step(1, (np.zeros((4, 42)), None))
        gate.step(1)
        gate.step(1)
        with self.assertRaisesRegex(ValueError, "feature clock"):
            gate.step(1)

    def test_pending_cancelled_when_voice_returns(self):
        gate = Endpoint("fixed", 1, {})
        p = [1] * 4 + [0] * 9 + [1] * 4 + [0] * 100
        emitted = [result for v in p if (result := gate.step(v)) is not None]
        self.assertEqual(emitted, [(17 + 11) * 32])
