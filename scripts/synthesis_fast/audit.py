from __future__ import annotations

import json
from collections import Counter, deque

from .bundle import ROOT, digest
from .study import RESULTS, persist

PROFILE = ROOT / "out/synthesis/native/wide:2:off:prof_2026-12-26_02-41-12_451.json"
REFERENCES = {
    "generator": "https://github.com/hexgrad/kokoro/blob/main/kokoro/istftnet.py",
    "winograd": "https://arxiv.org/abs/1509.09308",
    "numerical_error": "https://arxiv.org/abs/1803.10986",
    "blas_threads": "https://developer.apple.com/documentation/accelerate/blas_threading",
    "custom_operators": "https://onnxruntime.ai/docs/reference/operators/add-custom-op.html",
    "ort_threads": "https://onnxruntime.ai/docs/performance/tune-performance/threading.html",
    "ort_parallel_for": "https://github.com/microsoft/onnxruntime/blob/v1.32.0/onnxruntime/core/session/custom_ops.cc#L244-L267",
}


def events(path):
    with path.open() as lines:
        for line in lines:
            if line.lstrip().startswith("{"):
                yield json.loads(line.strip().rstrip(","))


def audit(path):
    operations, microseconds = Counter(), Counter()
    multiply_adds = Counter()
    prior = deque(maxlen=2)
    runs = 0
    extra_bytes = 0
    for item in events(path):
        name = item["name"]
        if item["cat"] == "Session" and name == "model_run":
            runs += 1
        if item["cat"] != "Node" or not name.endswith("_kernel_time"):
            continue
        op = item["args"]["op_name"]
        duration = item["dur"]
        microseconds["whole_graph"] += duration
        if "/generator/" not in name:
            continue
        microseconds["generator"] += duration
        if op == "SpeechConv":
            shapes = item["args"]["input_type_shape"]
            _, channels, length = shapes[0]["float"]
            _, _, taps = shapes[1]["float"]
            key = "unit_dilation" if name.split("/")[-2] in ("convs1.0", "convs2.0", "convs2.1", "convs2.2") else "dilated"
            operations[key] += 1
            microseconds[key] += duration
            if key == "unit_dilation":
                groups = (taps + 2) // 3
                multiply_adds["direct"] += length * channels**2 * taps
                multiply_adds["transformed"] += ((length + 15) // 16 * 4) * channels**2 * 6 * groups
                extra_bytes += channels**2 * (6 * groups - taps) * 4
        elif op == "SpeechSnake":
            if [key for key, _ in prior] != ["Mul", "Add"]:
                raise ValueError("Missing affine prefix")
            operations["affine_snake"] += 1
            microseconds["snake"] += duration
            microseconds["affine"] += sum(cost for _, cost in prior)
        elif op == "Gemm" and "/adain" in name:
            microseconds["style_projection"] += duration
        prior.append((op, duration))
    if not runs or operations != Counter(unit_dilation=32 * runs, dilated=16 * runs, affine_snake=48 * runs):
        raise ValueError("Unexpected operator counts")
    return dict(
        purpose="development_target_selection_only", runtime="archived_wide_two_thread_noncontrol",
        path=str(path.relative_to(ROOT)), sha256=digest(path), runs=runs, generator_counts=dict(operations),
        node_durations_us_overlapping_subtotals=dict(microseconds),
        matrix_multiply_adds_unit_dilation_only_excludes_transforms=dict(multiply_adds),
        expected_extra_filter_bytes=extra_bytes // runs, sources=REFERENCES,
    )


if __name__ == "__main__":
    RESULTS.mkdir(parents=True, exist_ok=True)
    persist(RESULTS / "audit.json", audit(PROFILE))
