import json
import unittest
import unittest.mock
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from adaptive_s2s.affect_exits import ExitReader, truncate
from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect
from scripts import v6_exits_gpu as gpu
from scripts import v6_listener_fit as fit


def example():
    torch.manual_seed(8125)
    model = StreamingAffect(EncoderConfig(width=16, heads=2, layers=12, pool_width=8, dropout=0.2))
    return (
        model.eval(),
        torch.randn(2, 32, 42),
        torch.arange(8)[None, :] < torch.tensor([5, 8])[:, None],
    )


class Taps(unittest.TestCase):
    def test_prefix_cache_logits_and_causality(self):
        model, audio, mask = example()
        record = {"config": asdict(model.cfg), "weights": model.state_dict()}
        reader = ExitReader(model).eval()
        with torch.no_grad():
            raw = reader(audio, mask)
            self.assertEqual(tuple(raw), (4, 8, 12))
            self.assertEqual(
                sum(p.numel() for p in reader.parameters()),
                sum(p.numel() for p in model.parameters()),
            )
            for depth, pair in raw.items():
                prefix = fit.network(truncate(record, depth)).eval()
                self.assertEqual(len(prefix.layers), depth)
                result = torch.stack(prefix(audio, mask)[:2], 1)
                torch.testing.assert_close(result, pair)
                early, state = prefix.encode(audio[:, :12])
                rest, cache = prefix.encode(audio[:, 12:], state)
                self.assertEqual(len(cache), depth)
                torch.testing.assert_close(torch.cat((early, rest), 1), prefix.encode(audio)[0])
                tail = audio.clone()
                tail[0, 20:] += 27
                torch.testing.assert_close(prefix(tail, mask)[0], result[:, 0])

    def test_gradient_stops_at_four(self):
        model, audio, mask = example()
        reader = ExitReader(model).train()
        reader(audio, mask)[4].square().mean().backward()
        self.assertGreater(float(model.layers[3].qkv.weight.grad.norm()), 0)
        self.assertIsNone(model.layers[4].qkv.weight.grad)
        for branch in (model.head, model.listener):
            self.assertGreater(float(branch[-1].weight.grad.norm()), 0)

    def test_training_does_not_change_dropout_schedule(self):
        model, audio, mask = example()
        reader = ExitReader(model).train()
        torch.manual_seed(291)
        logits = torch.stack(model(audio, mask)[:2], 1)
        sample = torch.rand(4)
        torch.manual_seed(291)
        torch.testing.assert_close(reader(audio, mask)[12], logits)
        torch.testing.assert_close(torch.rand(4), sample)

    def test_truncation_rejects_incomplete_parent_and_wrong_depth(self):
        model, _, _ = example()
        record = {"config": asdict(model.cfg), "weights": model.state_dict()}
        for d in (1, 0, 7, 16, 4.0, True):
            with self.assertRaises(ValueError):
                truncate(record, d)
        record["weights"].pop("layers.1.qkv.weight")
        with self.assertRaises(ValueError):
            truncate(record, 4)


def small_data():
    n = 72
    rng = np.random.default_rng(738)
    codes = np.tile([6, 7, 8], n // 3)
    ticks = rng.integers(3, 10, n)
    y = rng.integers(0, 6, n)
    frames = rng.integers(-22, 23, (int(ticks.sum()) * 4, 42), dtype=np.int8)
    frames[:, 0] = np.repeat(y * 18, ticks * 4)
    return fit.Examples(
        {
            "classes": codes,
            "ticks": ticks,
            "votes": np.eye(8)[y],
            "y": y,
            "frames": frames,
            "train": np.arange(n) < n // 2,
        },
        "mixed",
        "cpu",
    )


class SharedLearning(unittest.TestCase):
    def test_joint_objective_reaches_the_listener_at_every_depth(self):
        model, features, valid = example()
        reader = ExitReader(model)
        targets = torch.eye(8)[torch.tensor([[1, 0], [4, 4]])]
        classes = torch.tensor([6, 7])
        coefficients = [0.2, 0.8]
        raw = reader(features, valid)
        terms = [fit.losses(x, targets, classes, coefficients) for x in raw.values()]
        torch.testing.assert_close(
            gpu.loss(raw, targets, classes, coefficients, [0, 0, 1]), terms[-1]
        )
        torch.testing.assert_close(
            gpu.loss(raw, targets, classes, coefficients, [0.25, 0.25, 0.5]),
            (terms[0] + terms[1] + 2 * terms[2]) / 4,
        )
        with self.assertRaises(ValueError):
            gpu.loss(raw, targets, classes, coefficients, [0.5, 0.5, 0.5])

    def test_permutation_matching_and_final_only_selection(self):
        model, _, _ = example()
        data = small_data()
        train = json.loads(Path("experiments/encoder_v6/listener_growth_plan.json").read_bytes())
        train["train"].update({"epochs": 2, "batch_size": 18})
        initial = {"config": asdict(model.cfg), "weights": model.state_dict()}
        trials = []

        def quality(raw, targets, codes, options):
            number = len(trials)
            trials.append(number)
            return {
                "loss": [0.1, 0.1, 0.8, 0.3, 0.3, 0.3, 0.2, 0.4, 0.3][number % 9],
                "calibration": {"bias": [0.0] * 8, "temperature": 1.0, "listener_weight": 0.5},
            }

        with unittest.mock.patch.object(fit, "calibrate", side_effect=quality):
            final = gpu.fit(initial, data, train, 999, [0, 0, 1])
            shared = gpu.fit(initial, data, train, 999, [0.25, 0.25, 0.5])
            single = fit.fit(initial, data, train, 999)
        self.assertEqual(final[1]["selected"], 1)
        self.assertEqual(shared[1]["selected"], 1)
        self.assertEqual(shared[1]["steps"], 4)
        self.assertEqual(shared[1]["permutations"], single[1]["permutations"])
        self.assertEqual(shared[1]["permutations"], final[1]["permutations"])
        self.assertEqual(shared[1]["masks"], final[1]["masks"])
        self.assertEqual(shared[2].shape, (3, 3, 36, 2, 8))
        np.testing.assert_allclose(final[2][0], shared[2][0])
        np.testing.assert_allclose(final[2][:, -1], single[2], atol=1e-5)
        self.assertGreater(np.max(np.abs(shared[2][1] - final[2][1])), 1e-5)


class CheckpointSelection(unittest.TestCase):
    def test_best_early_exit_may_not_choose_a_separate_epoch(self):
        from scripts.run_v6_exits import check_epochs

        def metric(value):
            return {
                "loss": value,
                "calibration": {"temperature": 1.0, "listener_weight": 1.0, "bias": [0.0] * 8},
            }

        checks = [[metric(1.0), metric(1.0), metric(2.0)], [metric(1.2), metric(1.1), metric(1.9)]]
        record = {"grid": [{"depths": x} for x in checks], "selected": 1}
        self.assertEqual(check_epochs(record, checks, 2), 1)
        for broken in ([checks[1], checks[0]], [checks[0]], [checks[0], checks[0]]):
            with self.assertRaises(ValueError):
                check_epochs(record, broken, 2)
        with self.assertRaises(ValueError):
            check_epochs(record | {"selected": 0}, checks, 2)
        with self.assertRaises(ValueError):
            check_epochs(record | {"grid": [{"depths": x[:2]} for x in checks]}, checks, 2)
