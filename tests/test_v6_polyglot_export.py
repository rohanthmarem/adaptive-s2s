import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np
import torch

from adaptive_s2s import polyglot as poly
from scripts import v6_polyglot_export as export


def cores():
    g = poly.Geometry(width=16, heads=2, depth=3, taps=(1, 2, 3), limit=80, rank=2)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(296109)
        raw = poly.Encoder(g, causal=True).cpu().double().eval().requires_grad_(False)
    tuned = deepcopy(raw)
    tuned.layers[0].fc2.bias.add_(0.2)
    return {"raw": raw, "poly": tuned}


class PortableChecks(unittest.TestCase):
    def setUp(self):
        self.models = cores()
        self.engine = export.Engine(deepcopy(self.models), "cpu")
        mel = (
            np.random.default_rng(296109)
            .normal(0, 0.4, (2, 128, 80))
            .astype(np.float32)
        )
        self.packet = export.packet(mel)
        self.ref = export.independent(self.models, self.packet)
        self.frames = self.engine.probe(self.packet)
        self.means = self.engine.encode(self.packet)

    def test_unequal_tied_prefixes_match_single_sequence_and_pool(self):
        self.assertEqual(self.packet["ticks"].tolist(), [16, 9, 16, 8, 13, 4, 1, 14])
        self.assertEqual(self.packet["mel"].shape, (648, 80))
        self.assertEqual(self.packet["mel"].dtype, np.float16)
        evidence = export.compare(self.ref, self.engine, self.packet)
        self.assertEqual(set(evidence), set(self.frames))
        self.assertTrue(all(row["internal"] <= 1e-7 for row in evidence.values()))
        self.assertTrue(all(row["pooled"] <= 0.003 for row in evidence.values()))

    def test_future_perturbation_is_local_to_half_tick_boundary(self):
        data, keep = export.future(self.packet)
        self.assertEqual(keep.shape, (324,))
        self.assertEqual(keep.sum(), (self.packet["ticks"] // 2).sum() * 4)
        self.assertTrue(
            np.array_equal(
                data["mel"][keep.repeat(2)], self.packet["mel"][keep.repeat(2)]
            )
        )
        self.assertTrue(np.all(data["mel"][~keep.repeat(2)] == 0))

    def test_hidden_drift_precedes_cast(self):
        ref = deepcopy(self.ref)
        ref["poly2"][-1, -1] += 1.1e-7
        with self.assertRaisesRegex(ValueError, "internal"):
            export.compare(ref, self.engine, self.packet)

    def test_finite_and_complete_activations_required(self):
        for bad in (
            {"raw1": self.frames["raw1"].astype(np.float32)},
            {"poly1": self.frames["poly1"][:-1]},
            {"poly2": np.full_like(self.frames["poly2"], np.nan)},
        ):
            with (
                self.subTest(arm=next(iter(bad))),
                patch.object(self.engine, "probe", return_value=self.frames | bad),
                self.assertRaises(ValueError),
            ):
                export.compare(self.ref, self.engine, self.packet)

    def test_change_below_tolerance_fails_reset(self):
        new = deepcopy(self.frames)
        new["raw1"][0, 0] += 1e-11
        for changed in (1, 2):
            runs = [self.frames] * 3
            runs[changed] = new
            with (
                patch.object(self.engine, "probe", side_effect=runs),
                self.assertRaisesRegex(ValueError, "prefix|replay"),
            ):
                export.compare(self.ref, self.engine, self.packet)

    def test_own_pool_must_be_byte_identical(self):
        self.means["poly2"][0, 0] += 1e-5
        with (
            patch.object(self.engine, "encode", return_value=self.means),
            self.assertRaisesRegex(ValueError, "pool"),
        ):
            export.compare(self.ref, self.engine, self.packet)

    def test_corrupted_evidence_rejected_by_reader(self):
        evidence = {
            str(seed): {
                key: {"internal": 0.0, "interface": 0.0, "pooled": 0.0}
                for key in export.KEYS
            }
            for seed in export.SEEDS
        }
        export.audit(evidence)
        for field, bad in (
            ("internal", 1.01e-7),
            ("pooled", 0.00301),
            ("interface", float("nan")),
            ("internal", True),
        ):
            broken = deepcopy(evidence)
            broken["296110"]["poly8"][field] = bad
            with self.subTest(metric=field), self.assertRaises(ValueError):
                export.audit(broken)
        del evidence["296109"]["raw4"]
        with self.assertRaises(ValueError):
            export.audit(evidence)
