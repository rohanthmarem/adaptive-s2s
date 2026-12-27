import unittest
from dataclasses import asdict

import numpy as np

from adaptive_s2s.affect_exits import DEPTHS, truncate
from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect
from scripts import v6_exits_report as out
from scripts import v6_exits_score as score


def calibration(k):
    return {
        "temperature": 0.7 + 0.1 * k,
        "listener_weight": k / 12.0,
        "bias": (np.arange(8) * k / 12).tolist(),
    }


class PrefixForecast(unittest.TestCase):
    def test_ordered_batches_and_per_exit_calibration(self):
        model = StreamingAffect(EncoderConfig(width=16, layers=12, heads=2, pool_width=8)).eval()
        initial = {"weights": model.state_dict(), "config": asdict(model.cfg)}
        ticks = np.array([2, 7, 1, 2, 5, 3, 10, 4, 4, 1, 2], np.int32)
        features = (
            np.random.default_rng(8).normal(size=(4 * int(ticks.sum()), 42)).astype(np.float32)
        )
        raw = {"ticks": ticks, "frames": features}
        configs = {d: calibration(d) for d in DEPTHS}
        actual = out.forecast(model, configs, raw, batch_size=3)
        self.assertEqual(tuple(actual), DEPTHS)
        for depth, payload in actual.items():
            prefix = out.run.gpu.listener.network(truncate(initial, depth)).eval()
            target = out.prior.forecast(prefix, configs[depth], raw, batch_size=4)
            for arm in ("actor", "listener"):
                np.testing.assert_allclose(payload[arm], target[arm], atol=4e-6)
        for bad in (
            raw | {"target": ticks},
            raw | {"ticks": ticks[:-1]},
            raw | {"frames": features[1:]},
        ):
            with self.assertRaises(ValueError):
                out.forecast(model, configs, bad)
        with self.assertRaises(ValueError):
            out.forecast(model, {4: configs[4]}, raw)
        with self.assertRaises(ValueError):
            out.forecast(model.train(), configs, raw)


class Conditions(unittest.TestCase):
    def test_early_comparison_and_distinct_preservation_reference(self):
        def channels(ce, vote, upper):
            return {
                "listener_ce": {"delta": ce, "ci": [ce - 0.03, upper]},
                "majority_accuracy": {"delta": vote},
            }

        baseline = {
            k: channels(-0.05, -0.01, -0.02) for k in (*score.reference.DOMAINS, "equal_domain")
        }
        keep = {k: channels(0.008, -0.01, 0.2) for k in baseline}
        keep["equal_domain"] = channels(0.008, -0.01, 0.024)
        self.assertTrue(all(score.gate(baseline, keep).values()))
        keep["equal_domain"] = channels(0.01, 0, 0.026)
        self.assertFalse(all(score.gate(baseline, keep).values()))
        self.assertFalse(
            all(score.gate(baseline, baseline | {"italian": channels(-0.1, -0.03, -0.04)}).values())
        )
        self.assertFalse(
            all(score.gate(baseline | {"ravdess": channels(0.01, 0.1, 0.06)}, baseline).values())
        )
        self.assertFalse(
            all(
                score.gate(
                    baseline | {"equal_domain": channels(-0.01, 0.1, -0.002)}, baseline
                ).values()
            )
        )

    def test_keys_cover_every_seed_and_depth(self):
        names = score.new_models()
        self.assertEqual(len(set(names)), 36)
        self.assertTrue(all(len(n.split(".")) == 4 for n in names))
        groups = {n.rsplit(".", 1)[0] for n in names} | {"mixed.matched", "mixed.grown"}
        for a, b in score.POLICY["compare"]:
            self.assertIn(a, groups)
            self.assertIn(b, groups)
        self.assertEqual(len(groups), 14)
