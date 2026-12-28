from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock


class Dispatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global torch, route, projected, verify
        scripts = str(Path(__file__).resolve().parents[1] / "scripts")
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
            cls.addClassCleanup(sys.path.remove, scripts)
        import torch
        from decode_prefill.checks import projected
        from decode_prefill_dispatch import verify
        from inkling_duplex import qwen_cpu_prefill as route

        if torch.get_num_threads() != 1:
            cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
            torch.set_num_threads(1)

    def setUp(self):
        self.x = torch.ones((1, 3, 1024), dtype=torch.float16)
        self.w = torch.nn.Parameter(torch.ones((512, 1024), dtype=torch.float16), requires_grad=False)
        self.kernel = Mock(operator=None)
        self.kernel.project.side_effect = torch.mm

    def mode(self, weight=None):
        w = self.w if weight is None else weight
        return route._Prefill(self.kernel, {w.data_ptr(): w}, 3)

    def rejected(self, call, weight=None):
        with torch.inference_mode():
            expected = call()
            with self.mode(weight) as scope:
                actual = call()
        self.assertEqual(scope.used, set())
        self.kernel.project.assert_not_called()
        self.assertTrue(torch.equal(expected.view(torch.int16), actual.view(torch.int16)))

    def test_exact_frozen_parameter_and_implicit_no_bias(self):
        with torch.inference_mode(), self.mode() as scope:
            actual = torch.nn.functional.linear(self.x, self.w, None)
        self.kernel.project.assert_called_once()
        self.assertEqual(scope.used, {self.w.data_ptr()})
        self.assertTrue(torch.equal(actual, torch.nn.functional.linear(self.x, self.w)))

    def test_aliased_alien_parameter(self):
        alien = torch.nn.Parameter(self.w.detach(), requires_grad=False)
        self.assertIsNot(alien, self.w)
        self.assertEqual(alien.data_ptr(), self.w.data_ptr())
        self.rejected(lambda: torch.nn.functional.linear(self.x, alien))

    def test_slice_with_identical_address_and_strides(self):
        alias = self.w[:, :]
        self.assertIsNot(alias, self.w)
        self.assertEqual(alias.stride(), self.w.stride())
        self.assertEqual(alias.data_ptr(), self.w.data_ptr())
        self.rejected(lambda: torch.nn.functional.linear(self.x, alias))

    def test_bias_must_not_dispatch(self):
        bias = self.x.new_full((512,), 4)
        self.rejected(lambda: torch.nn.functional.linear(self.x, self.w, bias))

    def test_transposed_weight_layout(self):
        bad = self.w.t().contiguous().t()
        self.assertFalse(bad.is_contiguous())
        self.rejected(lambda: torch.nn.functional.linear(self.x, bad), bad)

    def test_nonunit_input_strides(self):
        bad = self.x.new_ones((3, 2048))[:, ::2]
        self.assertEqual(bad.stride(), (2048, 2))
        self.rejected(lambda: torch.mm(bad, self.w.t()))

    def test_preexisting_or_rewrapped_transpose(self):
        view = self.w.t()
        self.rejected(lambda: torch.mm(self.x[0], view))
        self.rejected(lambda: torch.mm(self.x[0], self.w.t()[:, :]))

    def test_unverified_operator_cannot_silently_pass(self):
        self.kernel.operator = "aten.matmul.default"
        with torch.inference_mode(), self.assertRaisesRegex(ValueError, "projection_fallback"):
            projected(self.x[0], self.w, self.kernel)
        self.kernel.project.assert_not_called()

    def test_rejected_native_result_is_counted_as_fallback(self):
        self.kernel.project.side_effect = None
        self.kernel.project.return_value = None
        with torch.inference_mode(), self.assertRaisesRegex(ValueError, "projection_fallback"):
            projected(self.x[0], self.w, self.kernel)
        self.kernel.project.assert_called_once()

    def test_dispatch_audit_rejects_wrong_ops_geometry_and_ownership(self):
        op = verify.LINEAR
        call = dict(op=op, left=[[1, 3, 1024], [3072, 1024, 1]], right=[[512, 1024], [1024, 1]],
                    fp16_cpu=True, owner=True, no_bias=True, input_alias=True)
        record = dict(ops=[op], calls=[call], rows=3, depth=1024, width=512, weight="Parameter",
                      inference=True, stock_exact=True)

        def audit(row):
            return verify.operator(row, 3, 1024, 512, "Parameter")

        self.assertEqual(audit(record), op)
        for delta in (dict(ops=["aten.matmul.default"]), dict(calls=[call, call]), dict(inference=False),
                      dict(stock_exact=False), dict(ops=[op, "aten.add.Tensor"])):
            with self.assertRaises(ValueError):
                audit(record | delta)
        for delta in (dict(no_bias=False), dict(input_alias=False), dict(owner=False), dict(fp16_cpu=False),
                      dict(right=[[512, 1024], [1, 512]])):
            with self.assertRaises(ValueError):
                audit(record | {"calls": [call | delta]})
        mm = call | dict(op=verify.MM, left=[[3, 1024], [1024, 1]], right=[[1024, 512], [1, 1024]])
        flat = record | dict(ops=[verify.TRANSPOSE, "aten.view.default", verify.MM], calls=[mm])
        self.assertEqual(audit(flat), verify.MM)
        with self.assertRaises(ValueError):
            audit(flat | dict(ops=[verify.MM]))
