import argparse
import json
from pathlib import Path
from time import perf_counter_ns
from zipfile import ZipFile

import numpy as np
import torch

from adaptive_s2s.affect_runtime import AffectRuntime
from adaptive_s2s.segmented_tone import RecentToneStream
from adaptive_s2s.window_readout import WindowReadout
from scripts import v6_zed_replay as replay
from scripts.v6_cache import digest


def summarize(measurements):
    times = np.asarray(measurements, dtype=float) / 1e6
    encode, eager, graph = times.T
    quantiles = lambda x: np.percentile(x, [50, 95, 99]).tolist()
    return {
        "encode": quantiles(encode),
        "eager": quantiles(eager),
        "compiled": quantiles(graph),
        "combined_eager": quantiles(encode + eager),
        "combined_compiled": quantiles(encode + graph),
        "wins": int((graph < eager).sum()),
        "paired": quantiles(eager - graph),
    }


def run(bundle):
    docs, samples, _, stamp = replay.predictions(replay.seal())
    if stamp != json.loads(replay.AUDIT.read_bytes())["predictions"]:
        raise ValueError("Unrecognized replay")
    torch.set_num_threads(1)
    runtime = AffectRuntime.load(bundle)
    graph = WindowReadout(
        runtime, bundle / "recent.onnx", digest(bundle / "readout.pt")
    )
    stats = []
    probs = []
    with ZipFile(replay.ARCHIVE) as archive, torch.inference_mode():
        for i, (name, n) in enumerate(zip(docs, samples, strict=True)):
            audio = replay.pcm(archive.read("ZED/" + name + ".wav"))
            if len(audio) != n:
                raise ValueError("Changed recording")
            stream = RecentToneStream(runtime)
            blocks = np.pad(audio, (0, -n % 1280)).reshape(-1, 1280)
            for j, block in enumerate(blocks):
                start = perf_counter_ns()
                stream.push(block)
                end = perf_counter_ns()
                window = torch.cat(stream.segments[-graph.size :], dim=1)
                methods = [runtime.predict, graph.predict]
                elapsed = [end - start, 0, 0]
                values = [None, None]
                for k in (0, 1) if (j + i) % 2 == 0 else (1, 0):
                    begin = perf_counter_ns()
                    pred = methods[k](window)
                    elapsed[1 + k] = perf_counter_ns() - begin
                    values[k] = list(pred["probs"].values())
                stats.append(elapsed)
                probs.append(values)
    a, b = np.array(probs).transpose(1, 0, 2)
    np.testing.assert_allclose(a, b, rtol=2e-5, atol=2e-6)
    return {
        "source": digest(Path(__file__)),
        "clips": len(docs),
        "ticks": len(stats),
        "graph": digest(bundle / "recent.onnx"),
        "weights": digest(bundle / "readout.pt"),
        "max_error": float(np.abs(a - b).max()),
        "argmax_changed": int((a.argmax(1) != b.argmax(1)).sum()),
        "extra_bytes": (bundle / "recent.onnx").stat().st_size,
        "ms_p50_p95_p99": summarize(stats),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results = run(args.bundle)
    args.out.write_text(json.dumps(results, allow_nan=False, indent=2) + "\n")
    print(
        results["ticks"],
        results["max_error"],
        results["argmax_changed"],
        results["ms_p50_p95_p99"],
    )
