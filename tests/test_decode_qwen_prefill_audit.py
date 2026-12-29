from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global torch, dispatch, verify, F
        scripts = str(Path(__file__).resolve().parents[1] / "scripts")
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
            cls.addClassCleanup(sys.path.remove, scripts)
        import torch
        from torch.nn import functional as F
        from decode_prefill_validation import dispatch, verify

        if torch.get_num_threads() != 1:
            cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
            torch.set_num_threads(1)

    def setUp(self):
        def weight(n, k):
            return torch.nn.Parameter(torch.ones(n, k, dtype=torch.float16), requires_grad=False)

        self.x = torch.ones(1, 3, 8, dtype=torch.float16)
        self.up, self.down, self.head = weight(16, 8), weight(8, 16), weight(24, 8)
        self.weights = {w.data_ptr(): w for w in (self.up, self.down)}
        self.spec = dict(dispatch_operator=verify.LINEAR, validation_order=dict(shapes=[[3, 1]]),
                         micro=dict(shapes=[[8, 16, 1], [16, 8, 1]]), audit=dict(raw_projections=2))
        self.enterContext(torch.inference_mode())

    def mode(self, profile=False):
        return dispatch.Dispatch(self.weights, self.head, 3, profile=profile)

    def hidden(self, x):
        return F.linear(F.linear(x, self.up), self.down)

    def step(self, x):
        return F.linear(self.hidden(x)[:, -1], self.head)

    def example(self):
        original = self.step(self.x)
        with self.mode(profile=True) as mode:
            start = dispatch.now()
            result = self.step(self.x)
            elapsed = [b - a for a, b in zip(start, dispatch.now(), strict=True)]
        self.assertTrue(torch.equal(original.view(torch.int16), result.view(torch.int16)))
        return dict(dispatch=mode.finish(1), components=mode.samples, ops=mode.ops, elapsed=elapsed)

    def test_linear_profile_has_two_projections_one_last_head(self):
        record = self.example()
        verify.dispatch(record["dispatch"], self.spec, 0, 1)
        verify.components(record)
        self.assertEqual(record["ops"]["dense_prefill"], {"aten.linear.default": 2})
        self.assertEqual(record["ops"]["last_position_head"], {"aten.linear.default": 1})
        self.assertEqual(record["dispatch"]["cached"], 0)

    def test_count_once_per_step_and_exclude_unowned_layers(self):
        foreign = self.up.clone()
        with patch.object(dispatch, "now", side_effect=AssertionError), self.mode() as mode:
            for x in (self.x, self.x[:, :1], self.x[:, :1]):
                F.linear(x, foreign)
                self.step(x)
        row = mode.finish(3)
        verify.dispatch(row, self.spec, 0, 3)
        self.assertEqual((row["prefill"], row["cached"], row["heads"]), (2, 4, 3))
        self.assertEqual(mode.counts["remaining_linear"], 3)
        self.assertFalse(mode.samples)
        self.assertFalse(mode.ops)

    def test_owned_transpose_head_is_identified_once(self):
        with self.mode(profile=True) as mode:
            x = self.hidden(self.x)[:, -1]
            value = torch.mm(x, self.head.t())
        self.assertTrue(torch.equal(value, self.step(self.x)))
        self.assertEqual(mode.finish(1)["head_operator"], "aten.mm.default")
        self.assertEqual(mode.ops["last_position_head"], {"aten.mm.default": 1})

    def test_duplicate_projection_stops_and_restores(self):
        current = torch.utils._python_dispatch._get_current_dispatch_mode
        original = current()
        with self.assertRaisesRegex(ValueError, "duplicate_projection"), self.mode():
            F.linear(self.x, self.up)
            F.linear(self.x, self.up)
        self.assertIs(current(), original)
        with self.mode() as mode:
            self.step(self.x)
        self.assertEqual(mode.finish(1)["prefill"], 2)

    def test_unowned_weight_alias_is_not_evidence(self):
        with self.assertRaisesRegex(ValueError, "foreign_or_changed_dense_operator"), self.mode():
            F.linear(self.x, self.up.detach())

    def test_reject_dense_mm_drift(self):
        with self.assertRaisesRegex(ValueError, "foreign_or_changed_dense_operator"), self.mode():
            torch.mm(self.x[0], self.up.t())

    def test_reject_biased_or_wrong_length_projection(self):
        with self.assertRaisesRegex(ValueError, "unexpected_bias"), self.mode():
            F.linear(self.x, self.up, self.x.new_ones((16,)))
        with self.assertRaisesRegex(ValueError, "dense_geometry"), self.mode():
            F.linear(self.x[:, :1], self.up)

    def test_reject_projection_with_nonunit_stride(self):
        bad = self.x.new_ones((1, 3, 16))[:, :, ::2]
        with self.assertRaisesRegex(ValueError, "dense_layout"), self.mode():
            F.linear(bad, self.up)

    def test_reject_early_head_missing_step_and_multiple_positions(self):
        with self.assertRaisesRegex(ValueError, "incomplete_step"), self.mode():
            F.linear(self.x[:, -1], self.head)
        with self.assertRaisesRegex(ValueError, "last_position_only"), self.mode():
            F.linear(self.hidden(self.x), self.head)
        with self.mode() as mode:
            self.hidden(self.x)
        with self.assertRaisesRegex(ValueError, "dispatch_coverage"):
            mode.finish(1)

    def test_reject_false_coverage_and_overlapping_component_clocks(self):
        record = self.example()
        for change in (dict(rows=2), dict(heads=0), dict(shapes=[[8, 16, 2]]),
                       dict(dense_operator=verify.MM), dict(unique=1), dict(cached=1)):
            with self.assertRaisesRegex(ValueError, "dispatch_evidence"):
                verify.dispatch(record["dispatch"] | change, self.spec, 0, 1)
        with self.assertRaisesRegex(ValueError, "overlapping_profile"):
            verify.components(record | {"elapsed": [0, 0, 0]})
        record["ops"]["dense_prefill"][verify.MM] += 1
        with self.assertRaisesRegex(ValueError, "profile_count"):
            verify.components(record)

    def test_profile_cannot_precede_scoring(self):
        events = [["profile", {}], ["row", {}]]
        with self.assertRaisesRegex(ValueError, "profile_before_timing"):
            verify.warm(events, self.spec, [])

    def test_raw_projection_detects_signed_zero_and_reports_ordinal(self):
        from decode_prefill_validation.study import ProjectionAudit

        layer = Mock(weight=self.up)
        values = self.x.new_zeros((1, 3, 16))
        original = ProjectionAudit()
        original.observe(layer, (self.x,), values)
        replay = ProjectionAudit(original)
        replay.observe(layer, (self.x,), values)
        self.assertEqual(replay.compared, values.nbytes)
        values.view(torch.int16)[0, 0, 0] = -32768
        with self.assertRaisesRegex(ValueError, "projection_0_.*prefill_linear_bits_1_of_96"):
            ProjectionAudit(original).observe(layer, (self.x,), values)

    def test_inventory_at_full_call_count_includes_all_cached_steps(self):
        matrices = [torch.nn.Parameter(torch.eye(8).half(), requires_grad=False) for _ in range(150)]
        weights = {w.data_ptr(): w for w in matrices}
        with dispatch.Dispatch(weights, self.head, 3) as mode:
            for values in (self.x, self.x[:, :1], self.x[:, :1]):
                x = values
                for w in matrices:
                    x = F.linear(x, w)
                head = F.linear(x[:, -1], self.head)
                self.assertTrue(torch.equal(x, values))
                self.assertTrue(torch.all(head == 8))
        row = mode.finish(3)
        self.assertEqual((row["prefill"], row["cached"], row["heads"]), (150, 300, 3))
        self.assertEqual(row["shapes"], [[8, 8, 150]])

    def test_unscored_profile_runs_only_first_and_last_then_restores(self):
        from decode_prefill_validation import study

        emitted = []
        self.spec["validation_order"]["shapes"] *= 8

        def fixture(model, bridge, row, stops, spec, arm, limit):
            self.assertEqual((arm, limit), ("stock", 1))
            self.assertIsInstance(study._get_current_dispatch_mode(), dispatch.Dispatch)
            self.step(row[0])
            return [42], {}

        def scope(model, length, profile):
            self.assertEqual(length, 3)
            self.assertTrue(profile)
            return self.mode(profile=True)

        initial = study._get_current_dispatch_mode()
        with patch.object(dispatch.Dispatch, "for_model", side_effect=scope), patch.object(study, "call", fixture):
            study.profile(None, None, [(self.x, None)] * 8, [], self.spec, lambda k, v: emitted.append((k, v)))
        self.assertIs(study._get_current_dispatch_mode(), initial)
        self.assertEqual([(key, row["index"]) for key, row in emitted], [("profile", 0), ("profile", 7)])
        for _, row in emitted:
            verify.components(row)
