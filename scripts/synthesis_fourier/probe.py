from __future__ import annotations

import math

from .bundle import LIBRARY, WIDTH, Counters, clock, elapsed, micrograph, schema, threads
from .study import CLOCKS, DILATIONS, RULES, aggregate, ratios, routing


def session(model, library):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.register_custom_ops_library(str(library))
    backend = ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])
    if backend.get_providers() != ["CPUExecutionProvider"]:
        raise ValueError("Unexpected kernel provider")
    return backend


def signal(rng, length):
    import numpy as np

    return rng.standard_normal((1, WIDTH, length), dtype=np.float32)


def filters(rng):
    import numpy as np

    w = rng.standard_normal((WIDTH, WIDTH, 11), dtype=np.float32) / np.float32(math.sqrt(WIDTH * 11))
    b = rng.standard_normal(WIDTH, dtype=np.float32) * np.float32(0.1)
    return w, b


def positions(length, dilation, rng):
    edges = {0, length - 1}
    for point in (5, 22, 44, 22 * 256):
        for step in (-1, 0, 1):
            pivot = point * dilation + step
            edges.update((pivot, length - 1 - pivot))
    edges.update(map(int, rng.integers(0, length, size=16)))
    return sorted(p for p in edges if 0 <= p < length)


def oracle(x, w, bias, dilation, at):
    import numpy as np

    padding = 5 * dilation
    samples = np.pad(x[0], ((0, 0), (padding, padding)))
    offsets = np.arange(11)[:, None] * dilation + np.array(at)[None, :]
    gather = samples[:, offsets].astype("d").reshape(11 * WIDTH, -1)
    weight = w.astype("d").reshape(WIDTH, 11 * WIDTH)
    return weight @ gather + bias[:, None].astype("d")


def impulse(proto, library, d):
    import numpy as np

    w = np.zeros((WIDTH, WIDTH, 11), dtype="f")
    b = np.zeros(WIDTH, dtype="f")
    for i in range(11):
        w[i, i, i] = 1
    backend = session(micrograph(proto, w, b, d, 1), library)
    worst = 0
    lengths = (1, 21, 22, 23, 1921, 5633, 11281)
    for n in lengths:
        x = np.zeros((1, WIDTH, n), dtype="f")
        for pos in (0, 1, 5 * d, 22 * d - 1, 22 * d, 22 * d + 1, 22 * 256 - 1, 22 * 256, n - 1):
            if 0 <= pos < n:
                x[0, :11, pos] = 0.75 if pos % 2 else -1.0
        reference = np.zeros_like(x)
        padded = np.pad(x, ((0, 0), (0, 0), (5 * d, 5 * d)))
        for i in range(11):
            reference[0, i] = padded[0, i, i * d:i * d + n]
        y, = backend.run(None, {"x": x})
        if y.shape != x.shape or not np.isfinite(y).all():
            raise ValueError("Nonfinite impulse or length drift")
        worst = max(worst, float(np.max(np.abs(y - reference))))
    return dict(taps=11, lengths=list(lengths), max_error=worst)


def accuracy(work):
    import numpy as np

    limits = RULES["accuracy"]
    rng = np.random.default_rng(limits["seed"])
    library = work / LIBRARY
    baseline = work / "bundles/margin" / LIBRARY
    tests = []
    impulses = {}
    lower = 1921
    with schema(work) as proto:
        for d in DILATIONS:
            impulses[str(d)] = impulse(proto, library, d)
            w, b = filters(rng)
            simple = session(micrograph(proto, w, b, d), baseline)
            force = session(micrograph(proto, w, b, d, 1), library)
            hybrid = session(micrograph(proto, w, b, d, lower), library)
            for n in limits["random_lengths"]:
                x = signal(rng, n)
                at = positions(n, d, rng)
                expected = oracle(x, w, b, d, at)
                original, = simple.run(None, {"x": x})
                result, = force.run(None, {"x": x})
                routed, = hybrid.run(None, {"x": x})
                if any(a.shape != x.shape or a.dtype != x.dtype or not np.isfinite(a).all()
                       for a in (original, result, routed)):
                    raise ValueError("Unusable layer output")
                before = original[0][:, at].astype("d")
                delta = result[0][:, at].astype("d") - expected
                snr = 10 * math.log10(float(np.sum(expected**2)) / max(float(np.sum(delta**2)), 1e-30))
                routed_as = original if n < lower else result
                tests.append(dict(
                    dilation=d, length=n, checked_scalars=len(at) * WIDTH,
                    routed_exact=bool(np.array_equal(routed.view("u4"), routed_as.view("u4"))),
                    direct_max_error=float(np.max(np.abs(before - expected))),
                    max_error=float(np.max(np.abs(delta))), snr_db=snr,
                ))
            del simple, force, hybrid
    worst = max(x["max_error"] for x in tests)
    impulse_error = max(x["max_error"] for x in impulses.values())
    snr = min(x["snr_db"] for x in tests)
    exact = all(x["routed_exact"] for x in tests)
    return dict(
        cases=len(tests), scalars=sum(x["checked_scalars"] for x in tests),
        tested_fallback_width=lower, routing_exact=exact, max_error=worst, minimum_snr_db=snr,
        max_impulse_error=impulse_error, impulses=impulses, rows=tests,
        passed=bool(worst <= limits["max_absolute_error"] and snr >= limits["minimum_snr_db"]
                    and exact and impulse_error <= limits["impulse_tolerance"]),
    )


def measure(backend, feed):
    begin = clock()
    result, = backend.run(None, feed)
    timing = elapsed(begin)
    if result.shape != feed["x"].shape:
        raise ValueError("Operator lost samples")
    return timing


def benchmark(work):
    import numpy as np

    limits = RULES["kernel"]
    rng = np.random.default_rng(limits["seed"])
    grid, initial = [], []
    library = work / LIBRARY
    baseline = work / "bundles/margin" / LIBRARY
    initial_threads = threads()
    with schema(work) as proto:
        for index, d in enumerate(DILATIONS):
            w, b = filters(rng)
            models = {"direct": micrograph(proto, w, b, d), "fourier": micrograph(proto, w, b, d, 1)}
            backends = {}
            order = tuple(models)
            start = {}
            for mode in order[::-1] if index % 2 else order:
                begin = clock()
                backends[mode] = session(models[mode], library if mode == "fourier" else baseline)
                start[mode] = elapsed(begin)
            pack = Counters(library).snapshot()[0]
            if pack["bytes"] != RULES["hypothesis"]["additional_weight_bytes_including_direct_fallback"] // 12:
                raise ValueError("Unaccounted prepacking")
            initial.append(dict(dilation=d, sessions=start, weight_preparation=pack["timing"]["preparation"],
                                packed_bytes=pack["bytes"], active_worker_threads=threads()))
            for shape, n in enumerate(limits["lengths"]):
                inputs = {"x": signal(rng, n)}
                first = order[::-1] if (shape + index) % 2 else order
                cold = {mode: measure(backends[mode], inputs) for mode in first}
                records = {mode: [] for mode in order}
                for rep in range(limits["repeats"]):
                    for mode in first[::-1] if rep % 2 else first:
                        records[mode].append(measure(backends[mode], inputs))
                medians = {mode: aggregate(records[mode]) for mode in order}
                grid.append(dict(
                    dilation=d, length=n, cold_per_shape=cold, first=first[0], **medians,
                    ratios=ratios(medians["direct"], medians["fourier"]),
                    sum_by_arm={arm: {k: sum(x[k] for x in records[arm]) for k in CLOCKS} for arm in order},
                    paired=records,
                ))
            del backends
    minimum = routing(grid)
    actual = minimum if any(minimum.values()) else {str(d): 1 for d in DILATIONS}
    return dict(
        kernel_ort_threads=1, workers=1, initial_threads=initial_threads, setup=initial,
        shapes=grid, minimum=minimum, profile_minimum=actual, eligible=any(minimum.values()),
    )
