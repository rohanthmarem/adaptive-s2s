import argparse
import json
from pathlib import Path
from time import perf_counter_ns
from zipfile import ZipFile

import numpy as np

from scripts import v6_zed as zed
from scripts import v6_zed_replay as replay
from scripts.v6_cache import digest


def restrict(blocks):
    result = []
    for x in blocks:
        if (
            x.ndim != 2
            or not len(x)
            or x.shape[1] < len(zed.LABELS)
            or not np.all(np.isfinite(x))
            or np.any(x < 0)
            or not np.allclose(x.sum(1), 1)
        ):
            raise ValueError("Invalid probability trace")
        p = x[:, : len(zed.LABELS)]
        total = p.sum(1, keepdims=True)
        if np.any(total <= 0):
            raise ValueError("All reference classes suppressed")
        result.append(p / total)
    return result


def open_rates(y, p):
    if abs(len(p) - len(y)) > 1 or len(p) == 0:
        raise ValueError("Duration changed")
    if len(p) < len(y):
        p = np.concatenate((p, p[-1:]))
    chosen = p[: len(y)].argmax(1)
    right = np.eye(p.shape[1])[chosen, : y.shape[1]] * y
    return 1 - right.sum() / y.sum(), y[chosen >= y.shape[1]].sum() / y.sum()


def open_error(ref, blocks):
    rates = [open_rates(y, p) for y, p in zip(ref, blocks, strict=True)]
    miss, outside = np.mean(rates, axis=0)
    return {"mean": float(miss), "outside": float(outside)}


def collect(encoder, ids, samples):
    import torch

    from adaptive_s2s.affect_runtime import AffectRuntime
    from adaptive_s2s.causal_prosody import AFFECT_LABELS
    from inkling_duplex.engine import Settings

    torch.set_num_threads(1)
    runtime = AffectRuntime.load(encoder)
    settings = Settings(affect_encoder=str(encoder), recent_affect=True)
    labels = [*zed.LABELS, *(x for x in AFFECT_LABELS if x not in zed.LABELS)]
    by_rule = {"recent": [], "prefix": []}
    times = []
    with ZipFile(replay.ARCHIVE) as archive, torch.inference_mode():
        for name, n in zip(ids, samples, strict=True):
            stream = settings.affect_stream(runtime)
            audio = replay.pcm(archive.read("ZED/" + name + ".wav"))
            if len(audio) != n:
                raise ValueError("Unexpected recording length")
            chunks = np.pad(audio, (0, -len(audio) % 1280)).reshape(-1, 1280)
            recent = []
            for t, block in enumerate(chunks, 1):
                before = perf_counter_ns()
                stream.push(block)
                middle = perf_counter_ns()
                prediction = stream.predict(t)["probs"]
                stop = perf_counter_ns()
                recent.append([prediction[k] for k in labels])
                times.append((middle - before, stop - middle, stop - before))
            hidden = stream.bridge_ticks()[0]
            span = [(0, t) for t in range(1, len(chunks) + 1)]
            indices = [AFFECT_LABELS.index(k) for k in labels]
            prefix = runtime.window_probabilities(hidden, span)[:, indices].numpy()
            exact = runtime.window_probabilities(
                hidden, [(max(0, t - stream.window_ticks), t) for _, t in span]
            )[:, indices]
            np.testing.assert_allclose(recent, exact.numpy(), atol=2e-6, rtol=2e-5)
            by_rule["recent"].append(np.asarray(recent))
            by_rule["prefix"].append(prefix)
    return (
        by_rule,
        labels,
        np.percentile(np.asarray(times) / 1.0e6, [50, 95, 99], axis=0).T.tolist(),
    )


def run(encoder):
    first = json.loads(replay.AUDIT.read_bytes())
    frozen = replay.seal()
    docs, samples, prior, stamp = replay.predictions(frozen)
    if stamp != first["predictions"]:
        raise ValueError("Expected original reference")
    graph = digest(encoder / "ticks.onnx")
    readout = digest(encoder / "readout.pt")
    package = json.loads((replay.AUDIT.parent / "trace_gamma232.json").read_bytes())
    if (graph, readout) != (package["graph"], package["readout"]):
        raise ValueError("Unexpected packaged encoder")
    probs, labels, times = collect(encoder, docs, samples)
    with ZipFile(replay.ARCHIVE) as z:
        rows, y, speakers = replay.references(
            docs, samples, json.loads(z.read("ZED/ZED.json"))
        )
    predictions = {}
    diagnostic = {}
    unconstrained = {}
    for name, ref in [
        ("recent", "guided_medium232_local"),
        ("prefix", "guided_medium232_causal_prefix"),
    ]:
        closed = restrict(probs[name])
        current = np.concatenate(closed)
        original = np.concatenate(prior[ref])
        predictions[name] = closed
        predictions[ref] = prior[ref]
        diagnostic[name] = {
            "ticks": len(current),
            "changed": int(np.sum(current.argmax(1) != original.argmax(1))),
            "mean_abs_probability_error": float(abs(current - original).mean()),
            "max_abs_probability_error": float(abs(current - original).max()),
        }
        unconstrained[name] = open_error(y, probs[name])
    for key in ["v5_local", replay.BENCHMARK, "always_neutral"]:
        predictions[key] = prior[key]
    result = replay.estimate(
        rows, y, speakers, predictions, "recent", replay.official()
    )
    for key in predictions.keys() & prior.keys():
        if not np.isclose(result["arms"][key]["EDER"], first["arms"][key]["EDER"]):
            raise ValueError("Changed reference scores")
    return {
        "kind": "post_hoc_quantized_stream_replay",
        "first": digest(replay.AUDIT),
        "graph": graph,
        "readout": readout,
        "ms_p50_p95_p99": dict(zip(["encode", "pool", "both"], times, strict=True)),
        "closed": result,
        "open": unconstrained,
        "order": labels,
        "vs_previous": diagnostic,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("encoder", type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    result = run(args.encoder)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["vs_previous"], result["ms_p50_p95_p99"])
    print(result["open"], result["closed"]["arms"]["recent"]["EDER"])
