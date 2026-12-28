from __future__ import annotations

import hashlib
import sys
import unittest

import torch
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from decode_kernels.analysis import valid
from decode_qwen_pair import now
from inkling_duplex import qwen_cpu_prefill as route


def elapsed(start):
    return [b - a for a, b in zip(start, now(), strict=True)]


def digest(value):
    return hashlib.sha256(memoryview(value.detach().view(torch.uint8).numpy())).hexdigest()


class Dispatch(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.operators = []
        self.mm = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.operators.append(str(func))
        if func is torch.ops.aten.mm.default:
            self.mm.append([(list(x.shape), list(x.stride()), str(x.dtype)) for x in args])
        return func(*args, **(kwargs or {}))


def data(depth, width, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(224, depth, generator=generator).half()
    w = torch.randn(width, depth, generator=generator).mul_(0.02).half()
    return x, w


def adversarial(x, w):
    x[0].fill_(1)
    w[:4].zero_()
    for row, (a, b, c, d) in enumerate(((0, 1, 2, 3), (4, 20, 36, 68), (5, 37, 69, 101))):
        x[0, a] = x[0, b] = 32768
        w[row, a], w[row, b] = 32768, -32768
        w[row, c] = w[row, d] = 1
    x[1].fill_(-0.0)
    x[2].fill_(2**-24)
    w[3, :3] = torch.tensor([2**-24, 2**-14, 65504.0])
    x[3, :4] = torch.tensor([65504.0, -65504.0, 2**-24, 2**-14])
    x[4, :4] = torch.tensor([-0.0, -2**-24, -2**-14, 1.0])


def reference(x, w, lanes=32, crossed=False):
    products = (w[:8].float() * x[0].float()).view(8, -1, lanes)
    total = torch.zeros(8, lanes, dtype=torch.float32)
    for term in products.unbind(1):
        total.add_(term)
    while lanes > 4:
        lanes //= 2
        total = total[:, :lanes] + total[:, lanes:]
    a, b, c, d = total.unbind(1)
    result = (a + c) + (b + d) if crossed else (a + b) + (c + d)
    return (result + 0.0).half()


def equal(left, right):
    return left.shape == right.shape and torch.equal(left.view(torch.int16), right.view(torch.int16))


def projected(x, w, kernel):
    with route._Prefill(kernel, {w.data_ptr(): w}, x.shape[0]) as scope:
        answer = F.linear(x.unsqueeze(0), w)
    valid(scope.used == {w.data_ptr()}, "projection_fallback")
    return answer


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
        trace = Dispatch()
        with trace:
            example = F.linear(x[:111].unsqueeze(0), w)
        emit("dispatch", dict(depth=depth, width=width, ops=trace.operators, mm=trace.mm))
        valid(trace.mm == [[([111, depth], [depth, 1], "torch.float16"),
                            ([depth, width], [1, depth], "torch.float16")]], "stock_mm_dispatch")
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


def benchmark(spec, pin, emit):
    plan = spec["micro"]
    for mirror in (0, 1):
        start = now()
        kernel = route._Kernel(spec["library"], pin)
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
    from test_decode_qwen_prefill import Prefill

    tests = unittest.defaultTestLoader.loadTestsFromTestCase(Prefill)
    names = [t._testMethodName for t in tests]
    result = unittest.TextTestRunner(stream=sys.stderr, failfast=True).run(tests)
    emit("tests", dict(names=names, tests=result.testsRun, errors=len(result.errors),
                       failures=len(result.failures), skipped=len(result.skipped)))
    valid(result.wasSuccessful() and result.testsRun == spec["unit_tests"] and not result.skipped, "unit")
    with torch.inference_mode():
        kernel = route._Kernel(spec["library"], pin)
        parity(spec, kernel, emit)
        del kernel
        emit("parity_complete", {"all": True})
        benchmark(spec, pin, emit)
