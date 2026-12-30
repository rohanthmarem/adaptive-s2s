import json
import unittest
from copy import deepcopy

import torch

from adaptive_s2s import polyglot as poly
from scripts import v6_polyglot_parity as prior
from scripts import v6_polyglot_precision as cpu


class TestCpuPrecision(unittest.TestCase):
    def setUp(self):
        prior.native_cpu()
        torch.manual_seed(92)
        g = poly.Geometry(width=16, heads=2, depth=3, taps=(1, 2, 3), limit=80, rank=2)
        self.teacher = poly.Encoder(g).eval().requires_grad_(False)
        self.values = {
            k: torch.randn_like(v) * 0.04
            for k, v in poly.convert(self.teacher).named_parameters()
            if v.requires_grad
        }
        self.x = torch.randn(2, 48, 80).half().float()
        self.rule = json.loads(prior.inputs.PLAN.read_bytes())["parity"]

    def test_does_not_change_frozen_teacher_storage(self):
        before = {k: (p.data_ptr(), p.clone()) for k, p in self.teacher.named_parameters()}
        candidate = cpu.build(self.teacher, self.values)
        self.assertFalse(candidate.training)
        self.assertTrue(candidate.causal)
        for name, p in self.teacher.named_parameters():
            address, value = before[name]
            self.assertEqual((p.data_ptr(), p.dtype), (address, torch.float32))
            self.assertTrue(torch.equal(p, value))
        self.assertTrue(
            all(not p.requires_grad and p.dtype == torch.double for p in candidate.parameters())
        )

    def test_merge_uses_unrounded_weights_and_rounds_only_the_taps(self):
        model = cpu.build(self.teacher, self.values)
        reference = prior.student(deepcopy(self.teacher), self.values).double()
        for actual, want in zip(model(self.x), reference(self.x.double()), strict=True):
            self.assertEqual(actual.dtype, torch.float32)
            self.assertTrue(torch.equal(actual, want.float()))
        w = reference.layers[0].fc1
        expected = w.weight + w.up.weight @ w.down.weight
        self.assertTrue(torch.equal(expected, model.core.layers[0].fc1.weight))
        self.assertFalse(torch.equal(expected, expected.float().double()))

    def test_interface_checks_padding_split_future_reset_and_reload(self):
        for state in (None, self.values):
            results = cpu.compare(self.teacher, state, self.x, self.rule)
            self.assertEqual(set(results), {"interface", "internal"})
            for part, errors in results.items():
                self.assertEqual(
                    set(errors),
                    {"merged", "prefix", "padding", "online", "split", "future", "reset", "reload"},
                )
                for k, taps in errors.items():
                    self.assertEqual(len(taps), 3)
                    cap = 1e-7 if part == "internal" else 0.003
                    self.assertLessEqual(
                        max(taps), 0 if k in ("future", "reset", "reload") else cap
                    )

    def test_cache_stays_double_and_belongs_to_one_owner(self):
        model = cpu.build(self.teacher, None)
        other = cpu.build(self.teacher, None)
        _, state = model.step(self.x[:, :8])
        self.assertEqual(state.mel.dtype, torch.float64)
        for k, v in state.cache:
            self.assertEqual((k.dtype, v.dtype), (torch.float64, torch.float64))
        with self.assertRaises(ValueError):
            other.step(self.x[:, 8:], state)

    def test_no_silent_promotion_or_gradient(self):
        model = cpu.build(self.teacher, None)
        for invalid in (
            self.x.double(),
            self.x.half(),
            self.x.clone().requires_grad_(True),
            self.x * float("nan"),
        ):
            with self.assertRaises(ValueError):
                model(invalid)
            with self.assertRaises(ValueError):
                model.step(invalid)
        with self.assertRaises(ValueError):
            model.train()(self.x)
        with self.assertRaises(ValueError):
            model.eval().float()(self.x)

    def test_wrong_adapter_and_precision_rejected(self):
        with self.assertRaises(ValueError):
            cpu.build(self.teacher, {})
        with self.assertRaises(ValueError):
            cpu.build(self.teacher.double(), self.values)

    def test_alias_of_mutable_teacher_is_not_used(self):
        model = cpu.build(self.teacher, self.values)
        last = model(self.x)
        self.teacher.layers[0].fc1.weight.zero_()
        for a, b in zip(last, model(self.x), strict=True):
            self.assertTrue(torch.equal(a, b))

    def test_finite_inputs_must_give_finite_taps(self):
        model = cpu.build(self.teacher, None)
        with torch.no_grad():
            model.core.conv1.weight[0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            model(self.x)
