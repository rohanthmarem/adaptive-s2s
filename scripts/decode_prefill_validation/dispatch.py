from __future__ import annotations

from collections import Counter, defaultdict

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from decode_kernels.analysis import valid
from decode_prefill_dispatch.verify import LINEAR, MM, TRANSPOSE
from decode_qwen_pair import now
from inkling_duplex.qwen_cpu_prefill import _projections


class Dispatch(TorchDispatchMode):
    def __init__(self, weights, head, length, *, profile=False):
        super().__init__()
        valid(weights and head.data_ptr() not in weights and length > 1, "invalid_dispatch_inventory")
        valid(all(address == w.data_ptr() for address, w in weights.items()), "weight_address")
        self.weights = weights
        self.head = head
        self.length = length
        self.profile = profile
        self.seen = set()
        self.steps = 0
        self.head_view = None
        self.head_operator = None
        self.shapes = Counter()
        self.counts = Counter()
        self.samples = defaultdict(lambda: [0, 0, 0, 0])
        self.ops = defaultdict(Counter)

    @classmethod
    def for_model(cls, model, length, *, profile=False):
        weights = _projections(model)
        head = model.get_output_embeddings().weight
        valid(len(weights) == 150 and head.shape == (248320, 1024), "unregistered_model_geometry")
        return cls(weights, head, length, profile=profile)

    def _projection(self, name, x, w):
        address = w.data_ptr()
        valid(name == LINEAR and w is self.weights[address], "foreign_or_changed_dense_operator")
        valid(address not in self.seen, "duplicate_projection")
        rows = 1 if self.steps else self.length
        valid(x.shape == (1, rows, w.size(1)), f"dense_geometry_{tuple(x.shape)}_{tuple(w.shape)}")
        if not self.steps:
            valid(x.stride() == (rows * w.size(1), w.size(1), 1) and w.stride() == (w.size(1), 1),
                  f"dense_layout_{tuple(w.shape)}_{tuple(x.stride())}_{tuple(w.stride())}")
            self.shapes[w.size(1), w.size(0)] += 1
        self.seen.add(address)
        return "cached_dense" if self.steps else "dense_prefill"

    def _head(self, name, x, w):
        valid(self.seen == self.weights.keys(), "incomplete_step")
        valid(x.shape == (1, self.head.size(1)), "last_position_only")
        valid((name == LINEAR and w is self.head)
              or (name == MM and w is self.head_view and w.shape == self.head.shape[::-1]
                  and w.stride() == (1, self.head.size(1))), "foreign_head")
        valid(self.head_operator in (None, name), "changed_head_operator")
        self.head_operator = name
        self.head_view = None
        self.seen.clear()
        self.steps += 1
        return "last_position_head"

    def _classify(self, name, args, kwargs):
        if name in (LINEAR, MM, "aten.matmul.default"):
            x, w = args[:2]
            address = w.data_ptr()
            if address in self.weights or address == self.head.data_ptr():
                valid(not kwargs and (len(args) == 2 or len(args) == 3 and args[2] is None), "unexpected_bias")
                valid(all(t.dtype == torch.float16 and t.device.type == "cpu" for t in (x, w)), "operand_type")
                if address in self.weights:
                    return self._projection(name, x, w)
                return self._head(name, x, w)
            return {LINEAR: "remaining_linear", MM: "remaining_mm"}.get(name, "matmul")
        if name in ("aten.convolution.default", "aten.conv1d.default"):
            groups = args[-1] if len(args) >= 7 else (kwargs or {}).get("groups", 1)
            if groups == 6144:
                return "depthwise"
        if "linalg_solve_triangular" in name:
            return "triangular"
        if "scaled_dot_product" in name:
            return "sdpa"
        if name == "aten.bmm.default":
            return "batched_mm"
        return "other"

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = str(func)
        group = self._classify(name, args, kwargs)
        self.counts[group] += 1
        if self.profile:
            start = now()
        output = func(*args, **(kwargs or {}))
        if self.profile:
            end = now()
            sample = self.samples[group]
            for i, (a, b) in enumerate(zip(start, end, strict=True)):
                sample[i] += b - a
            sample[3] += 1
            self.ops[group][name] += 1
        if name == TRANSPOSE and args[0] is self.head:
            self.head_view = output
        return output

    def finish(self, steps):
        count = len(self.weights)
        valid(self.steps == steps > 0 and not self.seen and self.counts["dense_prefill"] == count
              and self.counts["cached_dense"] == count * (steps - 1)
              and self.counts["last_position_head"] == steps, "dispatch_coverage")
        return dict(rows=self.length, steps=steps, unique=count, prefill=self.counts["dense_prefill"],
                    cached=self.counts["cached_dense"], heads=self.counts["last_position_head"],
                    head_operator=self.head_operator, dense_operator=LINEAR,
                    shapes=[[k, n, c] for (k, n), c in sorted(self.shapes.items())])
