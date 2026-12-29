import argparse
import time
from pathlib import Path

import numpy as np
import torch

from adaptive_s2s import speaker_views as sv
from adaptive_s2s.affect_runtime import SAMPLES
from adaptive_s2s.speaker_stream import SpeakerReadout, SpeakerStream
from scripts import v6_fused_listener as old
from scripts import v6_speaker_views as views
from scripts.v6_cache import digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed

pool = views.pool
PLAN = pool.SPEC.with_name("speaker_stream_plan.json")
CFG = committed(PLAN)
OUT = PLAN.with_name("speaker_stream_test.json")
ROOT = pool.ROOT / "stream"


def heads(arm, record, meta):
    idx = views.select(record["cases"])
    if record["selected"] != idx:
        raise ValueError("Different speaker head selection")
    result = []
    for row in record["cases"][idx]:
        path, details = views.case(arm, idx, row["seed"], meta)
        model, stats = views.restore(path, details)
        if row != stats | {"file": digest(path), "seed": details["seed"]}:
            raise ValueError("Changed speaker head")
        result.append((model, stats["inverse_temperature"]))
    return result


def basis(path, expected):
    if digest(path) != expected:
        raise ValueError("Changed projection basis")
    with np.load(path, allow_pickle=False) as fields:
        if set(fields) != set(sv.Projection._fields):
            raise ValueError("Incorrect projection fields")
        return sv.Projection(**fields)


def reader(arm):
    if arm not in CFG["arms"]:
        raise ValueError("Unregistered streaming encoder")
    trained = committed(pool.FIT)
    record = trained["models"][arm]
    meta = trained["metadata"]
    if meta != views.signature() | {"projection": meta["projection"]}:
        raise ValueError("Different training protocol")
    names = views.PLAN["views"][arm]
    bases = {
        k: basis(pool.ROOT / "basis" / f"{k}.npz", meta["projection"][k])
        for k in dict.fromkeys(names)
    }
    picked = heads(arm, record, meta)
    return SpeakerReadout(names, bases, views.CFG["exponents"][record["selected"]], picked)


def build(arm, readout):
    seal = pool.previous.seal
    if arm not in CFG["arms"] or tuple(views.PLAN["views"][arm]) != readout.names:
        raise ValueError("Wrong speech readout")
    anchor = (
        seal.load_encoder("wide_delta") if arm == "wide" else seal.anchor_model(seal.job.design())
    )
    return SpeakerStream(anchor, old.runtime.build(True), readout)


@torch.inference_mode()
def baseline(values, models):
    history = np.full((len(values), views.ref.HISTORY), -1, dtype=np.int32)
    for i, row in enumerate(history):
        prior = np.arange(max(0, i - views.ref.HISTORY), i)
        row[: len(prior)] = prior
    x = torch.from_numpy(values)
    previous = torch.from_numpy(views.ref.features.reference(values, history))
    return torch.stack([model(x, previous)[0] * alpha for model, alpha in models], 1).numpy()


def feed(session, pcm, now=time.perf_counter_ns):
    if pcm.ndim != 1 or not len(pcm) or len(pcm) % SAMPLES or pcm.dtype != np.float32:
        raise ValueError("Expected a complete float32 turn")
    samples = pcm.reshape(-1, SAMPLES)
    times = []
    for i, tick in enumerate(samples):
        start = now()
        if not i:
            turn = session.stream()
        turn.push(tick)
        scores = session.commit(turn) if i + 1 == len(samples) else turn.scores()
        times.append((now() - start) / 1e6)
    return turn.vector(), scores.numpy(), times


def archive(path, meta, scores, vectors, times):
    lengths = np.array([len(x) for x in times], np.int64)
    values = np.array([v for t in times for v in t], np.float64)
    if (
        path.exists()
        or path.with_suffix(".json").exists()
        or not times
        or min(lengths) < 1
        or scores.shape != (len(lengths), 3, 8)
        or vectors.ndim != 2
        or len(vectors) != len(lengths)
        or not vectors.size
        or scores.dtype != np.float32
        or vectors.dtype != np.float32
        or not np.isfinite(values).all()
        or (values <= 0).any()
    ):
        raise ValueError("Invalid or already frozen trace")
    save(path, meta, {"scores": scores, "vectors": vectors, "timing": values, "lengths": lengths})
    return digest(path)


def read_trace(path, meta, identity, lengths):
    if digest(path) != identity:
        raise ValueError("Changed trace bytes")
    data = views.bank.block(path, meta, False)
    if (
        set(data) != {"scores", "vectors", "timing", "lengths"}
        or not np.array_equal(data["lengths"], lengths)
        or data["timing"].shape != (sum(lengths),)
        or data["timing"].dtype != np.float64
        or (data["timing"] <= 0).any()
        or len(data["scores"]) != len(lengths)
    ):
        raise ValueError("Incorrect stream length")
    traces = np.split(data["timing"], np.cumsum(lengths)[:-1])
    return data["scores"], data["vectors"], [row.tolist() for row in traces]


def reference_batch(arm, readout, domain, idx, sources):
    arrays, stamp = pool.sources(domain)
    if (
        stamp != sources
        or digest(views.path_for(arm, domain)) != committed(pool.PRED)["arrays"][arm][domain]["sha"]
    ):
        raise ValueError("Different batch evidence")
    projected = {
        k: sv.project(axis, arrays[k][idx], readout.power) for k, axis in readout.bases.items()
    }
    vectors = np.concatenate([projected[k] for k in readout.names], axis=1)
    return vectors, baseline(vectors, readout.heads)


def evaluate(readout, session, arm, domain, actors, sources, meta, identity):
    index = old.select(actors, CFG["verification"]["turns_per_actor"])
    if len(actors) != sources["rows"] or not len(index):
        raise ValueError("Listener panel changed")
    ref, expected = reference_batch(arm, readout, domain, index, sources)
    path = ROOT / arm / f"{domain}.npz"
    stamp = meta | {"arm": arm, "domain": domain, "positions": index.tolist()}
    with views.bank.panel(domain) as groups:
        [(ready, (ids, ticks, load))] = groups
        if ready or len(ids) != len(actors):
            raise ValueError("Expected recorded speech in frozen order")
        lengths = [int(ticks[i]) for i in index]
        if identity is None:
            if path.exists() or path.with_suffix(".json").exists():
                raise ValueError("Observations already exist")
            session.reset()
            scores, vectors, traces = [], [], []
            for i, n in zip(index.tolist(), lengths, strict=True):
                [pcm] = load(i, i + 1)
                if len(pcm) != SAMPLES * n:
                    raise ValueError("Different clip length")
                vector, score, times = feed(session, pcm)
                scores.append(score)
                vectors.append(vector)
                traces.append(times)
            identity = archive(path, stamp, np.stack(scores), np.stack(vectors), traces)
    actual, vectors, times = read_trace(path, stamp, identity, lengths)
    return identity, (expected, actual, ref, vectors, times)


def validate():
    pool.protocol()
    p = CFG["verification"]
    if (
        CFG["arms"] != ["wide", "speech"]
        or CFG["properties"]["samples_per_tick"] != SAMPLES
        or p["limits"] != old.LIMITS
        or p["threads"] != torch.get_num_threads()
        or p["iterations"] != 1
        or p["turns_per_actor"] != 10
        or tuple(p["corpora"]) != views.bank.DOMAINS
        or views.ref.HISTORY != 8
        or CFG["properties"]["tick_ms"] != old.CFG["deadline_ms"]
    ):
        raise ValueError("Unexpected replay protocol")
    return {
        "plan": sha(PLAN),
        "implementation": sha(Path("src/adaptive_s2s/speaker_stream.py")),
        "runner": sha(Path("scripts/v6_speaker_stream.py")),
        "fit": sha(pool.FIT),
        "predictions": sha(pool.PRED),
        "reference": old.validate(),
        "context": sha(pool.previous.job.LOCK),
        "views": views.signature(),
    }


def measure(arm, parts, frozen, meta, prior):
    readout = reader(arm)
    session = build(arm, readout).session() if prior is None else None
    groups, records = {}, {}
    trials, traces = [], []
    for domain in views.bank.DOMAINS:
        identity = None if prior is None else prior["records"][domain]
        if prior is not None and not identity:
            raise ValueError("Missing streaming receipt")
        key, data = evaluate(
            readout,
            session,
            arm,
            domain,
            parts[domain]["actors"],
            frozen["sources"][domain],
            meta,
            identity,
        )
        trials.append(data[:4])
        traces.extend(data[-1])
        groups[domain] = old.summarize(*data)
        records[domain] = key
        print(arm, domain, groups[domain]["time"]["p95"], flush=True)
    merged = [np.concatenate(group) for group in zip(*trials, strict=True)]
    groups["all"] = old.summarize(*merged, traces)
    return {"records": records, "corpora": groups}


def main(verify):
    if not verify and (OUT.exists() or ROOT.exists()):
        raise ValueError("Refuse to replace a prior run")
    previous = committed(OUT) if verify else None
    meta = validate()
    frozen = committed(pool.PRED)
    parts = views.src.prior.panel(False)
    basis = pool.study.ref.inputs(parts)
    if frozen["development"] != meta["fit"] or any(frozen[k] != v for k, v in basis.items()):
        raise ValueError("Changed development selections or actors")
    result = {"inputs": meta, "arms": {}}
    for arm in CFG["arms"]:
        prior = None if previous is None else previous["arms"][arm]
        data = measure(arm, parts, frozen, meta, prior)
        result["arms"][arm] = data
        group = data["corpora"]["all"]
        print(
            arm,
            group["pass"],
            group["top1"],
            group["score_max_error"],
            group["time"]["p95"],
            flush=True,
        )
    if validate() != meta:
        raise ValueError("Replay source changed")
    if verify:
        if previous != result:
            raise ValueError("Different observation after restoring score traces")
    else:
        write_once(OUT, result)
    print(digest(OUT), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--verify", action="store_true")
    torch.set_num_threads(1)
    main(cli.parse_args().verify)
