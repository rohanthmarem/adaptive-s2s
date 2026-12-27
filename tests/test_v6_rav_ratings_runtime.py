import copy
import json
import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

from scripts import v6_rav_ratings_runtime as runtime


class ListenerUpdate(unittest.TestCase):
    def setUp(self):
        self.calibration = {"temperature": 1.2, "listener_weight": .7, "bias": [.03] * 8}
        self.current = {
            "config": {"layers": 4, "width": 6},
            "calibration": dict(self.calibration, tone_threshold=.55),
            "pool": {"state": torch.zeros(2, 3)},
            "head": {"1.weight": torch.zeros(8, 6), "1.bias": torch.zeros(8)},
            "listener": {"1.weight": torch.zeros(8, 6), "1.bias": torch.zeros(8)},
            "acoustic_units": {"weights": torch.randn(6, 11)},
            "speaker_change": {"slope": .9},
            "rank_fusion": {"tag": "v5"},
            "layered_cache": True,
        }
        self.registered = copy.deepcopy(self.current)
        self.registered["head"]["1.bias"][:] = .3
        self.params = {
            "fixed.head.weight": np.zeros((8, 6), "f"),
            "fixed.head.bias": np.full(8, .3, "f"),
            "fixed.listener.weight": np.ones((8, 6), "f"),
            "fixed.listener.bias": np.arange(8, dtype="f"),
        }

    def patch(self):
        return runtime.patched(self.current, self.registered, self.params, self.calibration)

    def test_keeps_event_tokens_ranking_speaker_and_threshold(self):
        result = self.patch()
        for key in ("pool", "acoustic_units", "rank_fusion", "speaker_change"):
            self.assertIs(result[key], self.current[key])
        self.assertEqual(result["calibration"]["tone_threshold"], .55)
        self.assertEqual(self.current["head"]["1.bias"].sum().item(), 0)
        torch.testing.assert_close(result["head"]["1.bias"], torch.full((8,), .3))
        torch.testing.assert_close(result["listener"]["1.bias"], torch.arange(8).float())

    def test_no_mixing_incompatible_actors_pools_or_logits(self):
        for layer, key in [("head", "1.bias"), ("pool", "state")]:
            value = self.registered[layer][key]
            with self.subTest(layer=layer):
                self.registered[layer][key] = value + 1
                with self.assertRaises(ValueError):
                    self.patch()
                self.registered[layer][key] = value
        self.params["fixed.listener.bias"][4] = np.nan
        with self.assertRaises(ValueError):
            self.patch()

    def test_rejects_a_different_cache_or_threshold(self):
        self.calibration["tone_threshold"] = .1
        with self.assertRaises(ValueError):
            self.patch()
        del self.calibration["tone_threshold"]
        self.current["layered_cache"] = False
        with self.assertRaises(ValueError):
            self.patch()

    def test_accepts_exact_float_export_and_detects_bad_float_keys(self):
        result = self.patch()
        record = {
            "weights": {f"{layer}.{name}": t for layer in ("pool", "head", "listener")
                        for name, t in self.registered[layer].items()},
            "calibration": self.calibration,
        }
        fixed = runtime.float_reference(record, result)
        self.assertNotIn("tone_threshold", record["calibration"])
        self.assertEqual(fixed["calibration"]["tone_threshold"], .55)
        torch.testing.assert_close(fixed["weights"]["listener.1.bias"], torch.arange(8).float())
        del record["weights"]["pool.state"]
        with self.assertRaises(ValueError):
            runtime.float_reference(record, result)

    def test_rebinds_frozen_event_weights_only_if_graph_identical(self):
        from adaptive_s2s.continuous_events import CueHead
        from adaptive_s2s.event_stream import EventProfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old, new = root / "o", root / "n"
            for folder in old, new:
                folder.mkdir()
                (folder / "readout.pt").write_text(folder.name)
                (folder / "ticks.onnx").write_bytes(b"original")
            config = {"width": 4, "name": "temporal"}
            weights = root / "small_temporal.pt"
            torch.save({
                "meta": {"arm": "small_temporal"},
                "config": config,
                "state": CueHead(**config).state_dict(),
            }, weights)
            original = EventProfile.record(old, weights, (None, .98))
            profile = root / "event_head.json"
            profile.write_text(json.dumps(original))
            with self.assertRaisesRegex(ValueError, "original encoder"):
                EventProfile.load(profile, new)
            (new / "ticks.onnx").write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "graph"):
                runtime.package_events(old, new, profile)
            self.assertFalse((new / "event_head.json").exists())
            (new / "ticks.onnx").write_bytes(b"original")
            before, after = runtime.package_events(old, new, profile)
            self.assertEqual(before.cuts, after.cuts)
            self.assertEqual(before.encoder, after.encoder)
            self.assertTrue(runtime.same_state(before.head.state_dict(), after.head.state_dict()))
            new_profile = json.loads((new / "event_head.json").read_bytes())
            self.assertEqual(new_profile, original | {"readout": runtime.digest(new / "readout.pt")})
            self.assertEqual(json.loads(profile.read_bytes()), original)
            (new / weights.name).write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "original encoder"):
                EventProfile.load(new / "event_head.json", new)
