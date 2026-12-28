from __future__ import annotations

import sys
import unittest

import torch
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode, _get_current_dispatch_mode

from decode_kernels.analysis import valid
from decode_prefill.checks import adversarial, data, digest, elapsed, equal, projected, reference
from decode_prefill_dispatch.verify import LINEAR, MM, TRANSPOSE, operator
from decode_qwen_pair import now
from inkling_duplex import qwen_cpu_prefill as route


class Plain(TorchDispatchMode):
    def __init__(self, x, w):
        super().__init__()
        self.x = x
        self.w = w
        self.transpose = None
        self.ops = []
        self.calls = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = str(func)
        self.ops.append(name)
        if name in (LINEAR, MM):
            x, w = args[:2]
            owned = w is self.w if name == LINEAR else w is self.transpose
            self.calls.append(dict(
                op=name, left=[list(x.shape), list(x.stride())], right=[list(w.shape), list(w.stride())],
                input_alias=x.data_ptr() == self.x.data_ptr(), owner=owned and w.data_ptr() == self.w.data_ptr(),
                no_bias=not kwargs and (len(args) == 2 or len(args) == 3 and args[2] is None),
                fp16_cpu=all(v.device.type == "cpu" and v.dtype == torch.float16 for v in (x, w)),
            ))
        result = func(*args, **(kwargs or {}))
        if name == TRANSPOSE and args[0] is self.w:
            self.transpose = result
        return result


def observe(x, w, kind, emit):
    valid(_get_current_dispatch_mode() is None and torch.overrides._get_current_function_mode() is None,
          "external_mode")
    with Plain(x, w) as trace:
        traced = F.linear(x, w)
    original = F.linear(x, w)
    record = dict(rows=x.size(1), depth=x.size(2), width=w.size(0), weight=type(w).__name__,
                  inference=torch.is_inference_mode_enabled(), ops=trace.ops, calls=trace.calls,
                  stock_exact=equal(traced, original))
    emit(kind, record)
    return original, operator(record, x.size(1), x.size(2), w.size(0), type(w).__name__)


def plain(emit):
    x = torch.ones(1, 3, 1024, dtype=torch.float16)
    w = torch.ones(512, 1024, dtype=torch.float16)
    parameter = torch.nn.Parameter(w, requires_grad=False)
    with torch.inference_mode():
        _, op = observe(x, w, "plain", emit)
        _, frozen = observe(x, parameter, "plain", emit)
    valid(op == frozen, "parameter_dispatch")
    return op


def parity(spec, kernel, emit):
    available = torch._C._dispatch_has_kernel_for_dispatch_key("aten::mm", "CPU")
    valid(available, "unsupported_aten_backend")
    emit("backend", dict(cpu=available, mkldnn=torch.backends.mkldnn.is_available(),
                         capability=torch.backends.cpu.get_cpu_capability(),
                         cpu_threads=torch.get_num_threads(), interop=torch.get_num_interop_threads()))
    shapes = spec["micro"]["shapes"]
    valid(shapes == [[k, n, count] for (k, n), count in route.SHAPES.items()], "geometry_inventory")
    for pos, (depth, width, _) in enumerate(shapes):
        x, w = data(depth, width, spec["seed"] + pos)
        adversarial(x, w)
        initial = [digest(x), digest(w)]
        example, op = observe(x[:111].unsqueeze(0), w, "dispatch", emit)
        valid(op == kernel.operator, "changed_dispatch")
        correct = reference(x, w)
        valid(equal(example[0, 0, :8], correct), "stock_reduction")
        controls = [reference(x, w, n) for n in (16, 64)] + [reference(x, w, crossed=True)]
        valid(all(not equal(correct, alt) for alt in controls), "unidentified_reduction")
        emit("contract", dict(depth=depth, width=width, lanes=32, horizontal="01_23",
                              counterexample_bits=correct.view(torch.int16).tolist(),
                              rejected_bits=[alt.view(torch.int16).tolist() for alt in controls]))
        for m in spec["parity_rows"]:
            original = F.linear(x[:m].unsqueeze(0), w)
            candidate = projected(x[:m], w, kernel)
            if not equal(original, candidate):
                wrong = torch.count_nonzero(original.view(torch.int16) != candidate.view(torch.int16)).item()
                raise ValueError(f"native_bit_mismatch_{m}_{depth}_{width}_{wrong}")
            emit("exact", dict(shape=[m, depth, width], elements=m * width))
        valid(initial == [digest(x), digest(w)], "mutated_fixture")
        x[0, 0] = float("nan")
        valid(kernel.project(x[:3], w.t()) is None, "nonfinite_input")
        x[0, 0] = 1
        w[-1, -1] = float("inf")
        valid(kernel.project(x[:3], w.t()) is None, "nonfinite_weight")


def benchmark(spec, pin, op, emit):
    plan = spec["micro"]
    for mirror in (0, 1):
        start = now()
        kernel = route._Kernel(spec["library"], pin)
        kernel.operator = op
        emit("setup", dict(mirror=mirror, ns=elapsed(start)))
        shapes = list(enumerate(plan["shapes"]))
        for i, (k, n, _) in (reversed(shapes) if mirror else shapes):
            x, w = data(k, n, spec["seed"] + 100 + i)
            sizes = plan["rows"]
            for length in (reversed(sizes) if mirror else sizes):
                values = x[:length]
                original = F.linear(values.unsqueeze(0), w)
                valid(equal(original, projected(values, w, kernel)), "micro_warmup")
                for repeat in range(plan["repeats"]):
                    row = dict(key=[mirror, length, k, n], repeat=repeat)
                    arms = ["stock", "sme"] if (i + mirror + repeat) % 2 == 0 else ["sme", "stock"]
                    for arm in arms:
                        start = now()
                        result = F.linear(values.unsqueeze(0), w) if arm == "stock" else projected(values, w, kernel)
                        row[arm] = elapsed(start)
                        valid(equal(result, original), "micro_parity")
                    emit("sample", row | {"order": arms})


def run(spec, pin, emit):
    op = plain(emit)
    from test_decode_qwen_prefill import Prefill
    from test_decode_qwen_prefill_dispatch import Dispatch

    tests = unittest.TestSuite()
    for case in (Prefill, Dispatch):
        tests.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(case))
    names = [t._testMethodName for t in tests]
    valid(names == spec["test_names"] and len(names) == spec["unit_tests"], "test_inventory")
    result = unittest.TextTestRunner(stream=sys.stderr, failfast=True).run(tests)
    emit("tests", dict(names=names, tests=result.testsRun, errors=len(result.errors),
                       failures=len(result.failures), skipped=len(result.skipped)))
    valid(result.wasSuccessful() and result.testsRun == spec["unit_tests"] and not result.skipped, "unit")
    with torch.inference_mode():
        kernel = route._Kernel(spec["library"], pin)
        kernel.operator = op
        parity(spec, kernel, emit)
        del kernel
        valid(_get_current_dispatch_mode() is None and torch.overrides._get_current_function_mode() is None,
              "trace_not_removed")
        emit("parity_complete", {"all": True})
        benchmark(spec, pin, op, emit)
