import argparse
from time import perf_counter

import numpy as np
import torch

from scripts import v6_delivery_data as data
from scripts import v6_delivery_features as feats
from scripts import v6_delivery_pool as pool
from scripts import v6_delivery_pool_call as app
from scripts import v6_delivery_probe as probe
from scripts import v6_delivery_source as src
from scripts import v6_delivery_wire as wire
from scripts import v6_prosem as ps


def align(rows, entries, decode):
    lookup = {r["audio_sha256"]: r for r in rows}
    if len(lookup) != len(rows) or not rows:
        raise ValueError("Repeated audio source")
    results = {}
    for digest, blob in entries:
        if digest not in lookup or digest in results:
            raise ValueError("Unexpected or duplicate audio")
        meta = {k: lookup[digest][k] for k in ("duration_seconds", "sample_rate", "audio_sha256")}
        wave = decode(meta, blob)
        if (
            wave.dtype != np.float32
            or wave.ndim != 1
            or wave.size < 1280
            or not np.isfinite(wave).all()
        ):
            raise ValueError("Invalid speech recording")
        results[digest] = wave
    if set(results) != set(lookup):
        raise ValueError("Incomplete recordings")
    return [results[r["audio_sha256"]] for r in rows]


def compare(expected, values, origins, elapsed):
    result = wire.compare(expected, values, origins, 2e-4)
    costs = np.asarray(elapsed)
    if costs.shape != (len(expected),) or not np.isfinite(costs).all() or costs.min() < 0:
        raise ValueError("Clock records do not cover all recordings")
    return result | {
        "process_seconds": float(costs.sum()),
        "p95_seconds": float(np.quantile(costs, 0.95)),
    }


def evaluate(name, waves, step, held):
    from adaptive_s2s.causal_prosody import extract_causal_frames

    source, _ = app.call.listener(name)
    classifier, identity = app.readout(name)
    reader = source.attach(wire.Boundary())
    reference = []
    streamed = []
    origins = []
    elapsed = []
    try:
        for wave in waves:
            ticks = len(wave) // 1280
            if held is None:
                model = source.runtime.model
                x = feats.batch_frames(wave, extract_causal_frames)
                with torch.inference_mode():
                    values = model(
                        torch.from_numpy(x)[None], torch.ones((1, ticks), dtype=torch.bool)
                    )[2]
                    reference.append(probe.probabilities(classifier, values.numpy())[0])
            start = perf_counter()
            active = reader.begin()
            try:
                for i in range(0, len(wave), step):
                    active.push(wave[i : i + step])
                result = active.finish()
            finally:
                active.cancel()
            stream, origin = source.take(wave, result.speech.text)
            if stream.samples != ticks * 1280:
                raise ValueError("Lost a delivery step")
            origins.append(origin)
            streamed.append(app.estimate(stream, classifier))
            elapsed.append(perf_counter() - start)
    finally:
        reader.close()
    expected = np.asarray(reference) if held is None else held[name + ".pooled"]
    return compare(expected, np.asarray(streamed), origins, elapsed) | {"readout": identity}


def run(arm):
    spec = ps.checked(wire.DESIGN, ps.committed(wire.DESIGN))
    files = spec["files"] + [
        "scripts/v6_delivery_pool_call.py",
        "scripts/v6_delivery_pool_wire.py",
        "scripts/v6_delivery_pool.py",
    ]
    stamp = data.pins(files)
    held = None
    if arm == "development":
        models = pool.SOURCES
        waves = wire.recordings(spec["speech"])
        name = "pool_wire"
    else:
        models = [arm]
        meta = feats.panel("test")
        pairs = feats.align(src.pairs(src.read_index(), src.DATA["totals"])["test"], meta)
        waves = align([r for p in pairs for r in p], feats.shards("test"), src.decode)
        held = pool.posteriors()
        if sum(len(w) // 1280 for w in waves) != meta["ticks"]:
            raise ValueError("Changed signal length")
        name = "pool_wire_" + arm.replace(".", "_")
    block = spec["speech"]["block_samples"]
    stats = {}
    for model in models:
        stats[model] = evaluate(model, waves, block, held)
        print(model, stats[model], flush=True)
    if stamp != data.pins(files):
        raise ValueError("Sources changed")
    data.seal(
        name,
        {
            "source": stamp,
            "panel": arm,
            "step": block,
            "clips": len(waves),
            "ticks": sum(len(x) // 1280 for x in waves),
            "tails": sum(len(x) % 1280 for x in waves),
            "results": stats,
            "passed": all(s["pass"] for s in stats.values()),
            "classifiers": ps.committed(data.receipt("pool_dev")),
            "posteriors": ps.committed(data.receipt("pool_posteriors")),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["development", *pool.SOURCES])
    torch.set_num_threads(1)
    run(parser.parse_args().model)
