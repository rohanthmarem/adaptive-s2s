from __future__ import annotations

import math
import tempfile
from pathlib import Path

from .bundle import DOMAIN, HEADERS, model_class, pack, stage_headers
from .study import THREADS


def session(proto, library, taps):
    import onnxruntime as ort

    model = proto(ir_version=9)
    for domain, version in (("", 20), ("adaptive.speech", 1), (DOMAIN, 1)):
        model.opset_import.add(domain=domain, version=version)
    graph = model.graph
    graph.name = "synthesis_kernel_check"

    def feature(collection, name, dims):
        kind = collection.add(name=name).type.tensor_type
        kind.elem_type = 1
        for size in dims:
            item = kind.shape.dim.add()
            if isinstance(size, str):
                item.dim_param = size
            else:
                item.dim_value = size

    def op(domain, kind, inputs, output):
        return graph.node.add(name=output, domain=domain, op_type=kind, input=inputs, output=[output])

    features = [1, "channels", "frames"]
    feature(graph.input, "x", features)
    if taps:
        feature(graph.input, "w", ["channels", "channels", taps])
        feature(graph.input, "b", ["channels"])
        feature(graph.input, "pw", [6, "channels", "channels", (taps + 2) // 3])
        for conv in (
            op("adaptive.speech", "SpeechConv", ["x", "w", "b"], "direct"),
            op(DOMAIN, "SpeechStaticConv", ["x", "pw", "b"], "trial"),
        ):
            conv.attribute.add(name="group", type=2, i=1)
            for name, data in (("strides", [1]), ("dilations", [1]), ("pads", [taps // 2] * 2), ("kernel_shape", [taps])):
                conv.attribute.add(name=name, type=7, ints=data)
    else:
        coefficients = ["scale", "shift", "alpha", "inverse"]
        for name in coefficients:
            feature(graph.input, name, [1, "channels", 1])
        op("", "Mul", ["scale", "x"], "scaled")
        op("", "Add", ["scaled", "shift"], "affine")
        op("adaptive.speech", "SpeechSnake", ["affine", "alpha", "inverse"], "direct")
        op(DOMAIN, "SpeechAffineSnake", ["x", *coefficients], "trial")
    for key in ("direct", "trial"):
        feature(graph.output, key, features)
    options = ort.SessionOptions()
    options.intra_op_num_threads = THREADS
    options.log_severity_level = 3
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.register_custom_ops_library(str(library))
    return ort.InferenceSession(model.SerializeToString(), sess_options=options, providers=["CPUExecutionProvider"])


def probe(library):
    import numpy as np

    with tempfile.TemporaryDirectory() as stage:
        stage_headers(Path(stage), HEADERS)
        proto = model_class(Path(stage))
    rng = np.random.default_rng(7361)
    cases = [(3, n) for n in (1, 2, 5, 6, 7, 11, 15, 16, 17, 383, 384, 385, 1023, 1024, 1025, 2057)]
    cases.extend(((128, 23), (256, 17), (128, 1031)))
    minimum, maximum, static, affine, exact, impulses = math.inf, 0.0, 0, 0, 0, 0
    for taps in (0, 3, 7, 11):
        backend = session(proto, library, taps)
        if taps:
            for j in range(taps):
                w = np.zeros((1, 1, taps), dtype="f")
                w[0, 0, j] = 1
                x = np.zeros((1, 1, 1032), dtype="f")
                x[0, 0, (0, 17, 1023, 1031)] = (1.0, -1.0, 0.5, 0.75)
                direct, trial = backend.run(None, dict(x=x, w=w, pw=pack(w), b=np.zeros(1, dtype="f")))
                padded = np.pad(x, ((0, 0), (0, 0), (taps // 2, taps // 2)))
                expected = padded[:, :, j:j + x.shape[-1]]
                if not np.array_equal(direct, expected) or not np.allclose(trial, expected, rtol=0, atol=1e-6):
                    raise ValueError(f"Error in tap {j} of {taps} at zero padding or tile edge")
                impulses += 1
        for channels, frames in cases:
            x = rng.standard_normal((1, channels, frames), dtype=np.float32)
            if taps:
                w = rng.standard_normal((channels, channels, taps), dtype=np.float32) / np.float32(math.sqrt(taps * channels))
                b = rng.standard_normal(channels, dtype=np.float32)
                direct, trial = backend.run(None, dict(x=x, w=w, pw=pack(w), b=b))
                delta = direct.astype("d") - trial
                ratio = np.sum(direct.astype("d") ** 2) / max(1e-30, np.sum(delta**2))
                minimum = min(minimum, 10 * math.log10(ratio))
                maximum = max(maximum, float(np.max(np.abs(delta))))
                if not np.isfinite(trial).all() or minimum < 85 or maximum > 0.00008:
                    raise ValueError(f"Static filter mismatch {channels=} {frames=} {taps=} {minimum=} {maximum=}")
                static += 1
            else:
                dims = (1, channels, 1)
                scale = rng.standard_normal(dims, dtype=np.float32)
                shift = rng.standard_normal(dims, dtype=np.float32)
                alpha = rng.uniform(0.15, 2.5, size=dims).astype("f")
                direct, trial = backend.run(None, dict(x=x, scale=scale, shift=shift, alpha=alpha, inverse=1 / alpha))
                if not np.allclose(trial, direct, rtol=0, atol=1e-6):
                    raise ValueError(f"Affine activation mismatch {channels=} {frames=}")
                affine += 1
                exact += int(np.array_equal(direct.view("u4"), trial.view("u4")))
    return dict(static_random_cases=static, static_impulses=impulses, static_min_snr_db=round(minimum, 3),
                static_max_absolute_error=maximum, affine_cases=affine, affine_bitwise_exact=exact)
