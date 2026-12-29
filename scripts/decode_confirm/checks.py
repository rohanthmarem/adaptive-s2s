from __future__ import annotations

import sys
import unittest

import torch
from torch.utils._python_dispatch import _get_current_dispatch_mode

from decode_kernels.analysis import valid
from decode_prefill_dispatch.checks import parity, plain
from inkling_duplex import qwen_cpu_prefill as route


def run(spec, ticket, emit):
    op = plain(emit)
    valid(op == spec["dispatch_operator"] == "aten.linear.default", "operator_drift")
    from test_decode_confirmation import Confirmation
    from test_decode_qwen_prefill import Prefill
    from test_decode_qwen_prefill_audit import Audit
    from test_decode_qwen_prefill_dispatch import Dispatch

    tests = unittest.TestSuite()
    for case in (Prefill, Dispatch, Audit, Confirmation):
        tests.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(case))
    names = [t._testMethodName for t in tests]
    valid(names == spec["test_names"] and len(names) == spec["unit_tests"], "test_inventory")
    result = unittest.TextTestRunner(stream=sys.stderr, failfast=True).run(tests)
    emit("tests", dict(names=names, tests=result.testsRun, errors=len(result.errors),
                       failures=len(result.failures), skipped=len(result.skipped)))
    valid(result.wasSuccessful() and result.testsRun == spec["unit_tests"] and not result.skipped, "unit")
    with torch.inference_mode():
        kernel = route._approved(spec["checks_result"], spec["checks_sha256"])
        valid(kernel.operator == op and ticket["role"] == "checks", "receipt_operator")
        parity(spec, kernel, emit)
        del kernel
        valid(_get_current_dispatch_mode() is None and torch.overrides._get_current_function_mode() is None,
              "trace_not_removed")
        emit("parity_complete", {"all": True})
