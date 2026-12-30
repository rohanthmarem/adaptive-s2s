from __future__ import annotations

from time import perf_counter_ns

from .integrity import bits, dimensions, fork, require


SIZES = ((1024, 512), (1024, 2048), (1024, 3584), (1024, 4096), (2048, 1024), (3584, 1024), (1024, 32768))

SOURCE = """
const uint gid = thread_position_in_grid.x;
const uint column = (gid & 31u) * 4u;
const uint base = (gid >> 5) * 4u;
float a[4] = {0.0f};
float b[4] = {0.0f};
for (uint start = column; start < K; start += 128u) {
    float xa[4];
    float xb[4];
    #pragma unroll
    for (uint c = 0; c < 4; ++c) {
        xa[c] = float(left[start + c]);
        xb[c] = float(right[start + c]);
    }
    #pragma unroll
    for (uint row = 0; row < 4; ++row) {
        uint ix = (base + row) * K + start;
        #pragma unroll
        for (uint c = 0; c < 4; ++c) {
            float coefficient = float(weights[ix + c]);
            a[row] += coefficient * xa[c];
            b[row] += coefficient * xb[c];
        }
    }
}
#pragma unroll
for (uint row = 0; row < 4; ++row) {
    #pragma unroll
    for (ushort distance = 16; distance != 0; distance >>= 1) {
        a[row] += simd_shuffle_down(a[row], distance);
        b[row] += simd_shuffle_down(b[row], distance);
    }
    if (column == 0) {
        result_a[base + row] = half(a[row]);
        result_b[base + row] = half(b[row]);
    }
}
"""


def hardware(mx):
    require(mx.metal.is_available() and mx.default_device().type == mx.gpu, "metal_required")
    name = mx.device_info()["device_name"]
    require(name == "Apple M5", "device_changed")
    return name


class Twin:
    def __init__(self, mx):
        self.half = mx.float16
        self.calls = 0
        self.kernel = mx.fast.metal_kernel(
            name="d58_two_gemv", input_names=["weights", "left", "right"],
            output_names=["result_a", "result_b"], source=SOURCE, ensure_row_contiguous=True,
        )

    def __call__(self, matrix, left, right):
        rows, k = matrix.shape
        n = dimensions(k, rows)
        require(matrix.dtype == left.dtype == right.dtype == self.half
                and left.shape == right.shape and tuple(left.shape) in ((1, k), (1, 1, k)), "twin_shape")
        self.calls += 1
        output = (*left.shape[:-1], rows)
        return self.kernel(inputs=[matrix, left, right], template=[("K", k)], grid=(rows * 8, 1, 1),
                           threadgroup=(n * 32, 1, 1), output_shapes=[output, output],
                           output_dtypes=[self.half, self.half])


def verify_report(proof):
    require(proof["metal"] is True and proof["device"] == "Apple M5" and proof["models"] == 0
            and proof["kv_offsets"] == [255, 256, 257] and proof["rolled_back"] is True
            and type(proof["compile_and_first_ns"]) is int and proof["compile_and_first_ns"] > 0, "m5_roundtrip")
    expected = [(k, n, family) for k, n in SIZES for family in ("dense", "edge")]
    require(len(proof["cases"]) == len(expected), "primitive_count")
    for row, key in zip(proof["cases"], expected, strict=True):
        require((row["k"], row["rows"], row["family"]) == key and len(row["exact"]) == 2
                and all(b is True for b in row["exact"])
                and all(type(row[k]) is int and row[k] > 0 for k in ("native_ns", "pair_ns")), "primitive_parity")


def boundary(mx):
    from mlx_lm.models.cache import KVCache

    def extend(entry, n, sign):
        keys = mx.full((1, 2, n, 256), sign, dtype=mx.float16)
        entry.update_and_fetch(keys, -keys)
        mx.eval(entry.keys, entry.values)

    original = KVCache()
    extend(original, 255, 1)
    first = fork(original)
    extend(first, 1, 2)
    rejected = fork(first)
    extend(rejected, 1, 3)
    recovered = fork(first)
    extend(recovered, 1, 4)
    for entry, suffix in ((original, []), (first, [2]), (rejected, [2, 3]), (recovered, [2, 4])):
        expected = mx.array([1] * 255 + suffix, dtype=mx.float16).reshape(1, 1, -1, 1)
        full = mx.broadcast_to(expected, (1, 2, 255 + len(suffix), 256))
        require(entry.offset == full.shape[2] and bits(entry.keys[:, :, :entry.offset], full)
                and bits(entry.values[:, :, :entry.offset], -full), "kv_boundary")
    return [original.offset, first.offset, recovered.offset]


def fixture(mx, engine, k, size, family):
    import numpy as np

    rng = np.random.default_rng(58 + k + size)
    if family == "dense":
        values = rng.standard_normal((size + 2, k), dtype=np.float32)
        values *= 1 / 32
        data = values.astype(np.float16)
        del values
    else:
        edge = np.array([0, 0x8000, 1, 0x8001, 0x0400, 0x8400, 0x3BFF, 0xBBFF, 0x3003, 0xB003],
                        dtype=np.uint16).view(np.float16)
        data = edge[rng.integers(len(edge), size=(size + 2, k), dtype=np.uint8)]
    shape = (1, k) if size == 32768 else (1, 1, k)
    matrix, left, right = mx.array(data[2:]), mx.array(data[0].reshape(shape)), mx.array(data[1].reshape(shape))
    del data
    mx.eval(matrix, left, right)
    start = perf_counter_ns()
    native = [v @ matrix.T for v in (left, right)]
    mx.eval(*native)
    split = perf_counter_ns()
    paired = engine(matrix, left, right)
    mx.eval(*paired)
    end = perf_counter_ns()
    return dict(k=k, rows=size, family=family, native_ns=split - start, pair_ns=end - split,
                exact=[bool(bits(a, b)) for a, b in zip(native, paired, strict=True)])


def run(report):
    import mlx.core as mx

    from scripts import decode_d42
    from scripts.reasoning_audio_repair import apple_runtime

    _, runtime, proof = decode_d42.reference()
    checks = report["primitive"] = dict(metal=True, device=hardware(mx), models=0, cases=[], rolled_back=False)
    report["allocator"] = proof
    with apple_runtime.bound(runtime), decode_d42.capped(mx, proof):
        start = perf_counter_ns()
        engine = Twin(mx)
        for k, rows in SIZES:
            for family in ("dense", "edge"):
                result = fixture(mx, engine, k, rows, family)
                checks["cases"].append(result)
                if len(checks["cases"]) == 1:
                    checks["compile_and_first_ns"] = perf_counter_ns() - start
                require(all(result["exact"]), "primitive_mismatch")
        checks["kv_offsets"] = boundary(mx)
        checks["rolled_back"] = True
        verify_report(checks)
