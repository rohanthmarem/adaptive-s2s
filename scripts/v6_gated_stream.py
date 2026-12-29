import argparse
from pathlib import Path

import numpy as np
import torch

from adaptive_s2s import gated_stream as live
from adaptive_s2s import speaker_views as sv
from adaptive_s2s.affect_runtime import SAMPLES
from scripts import v6_gated_views as fit
from scripts import v6_speaker_stream as previous
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed

pool = fit.pool
old = previous.old
PLAN = pool.SPEC.with_name("wf_stream_plan.json")
CFG = committed(PLAN)
OUT = PLAN.with_name("wf_stream_test.json")
ROOT = pool.ROOT / "stream"
BASE = {"gated": "wide", "project": "speech"}


def protocol():
    v = CFG["verification"]
    p = CFG["properties"]
    if (
        list(BASE) != CFG["arms"]
        or v["limits"] != previous.CFG["verification"]["limits"]
        or v["corpora"] != list(fit.DOMAINS)
        or v["turns_per_actor"] != 10
        or v["iterations"] != 1
        or v["threads"] != 1
        or p["samples_per_tick"] != SAMPLES
        or p["tick_ms"] != 80
        or p["history"] != previous.CFG["properties"]["history"]
        or tuple(p["earlier_layers"]) != live.DEFAULT_LAYERS
        or not p["zero_lookahead"]
        or not CFG["no_default"]
    ):
        raise ValueError("Different streaming protocol")
    return CFG


def layout(arm):
    if arm not in BASE:
        raise ValueError("Unsupported listener")
    second = "wide_delta" if arm == "gated" else "small"
    names = tuple(fit.ARMS[arm])
    if names != ("small", second, "wf4", "wf8", "wf16"):
        raise ValueError("Changed WavLM readout order")
    return names


def reader(arm):
    names = layout(arm)
    trained = committed(pool.FIT)
    model = trained["models"][arm]
    meta = trained["metadata"]
    idx = model["selected"]
    if (
        meta != fit.signature() | {"projection": meta["projection"]}
        or type(idx) is not int
        or not 0 <= idx < len(fit.CFG["exponents"])
        or idx != fit.chosen(model)
    ):
        raise ValueError("Changed training selection")
    bases = {
        k: previous.basis(pool.ROOT / "pca" / f"{k}.npz", meta["projection"][k])
        for k in dict.fromkeys(names)
    }
    return live.reader(names, bases, fit.CFG["exponents"][idx], fit.readers(arm, model, meta))


def build(arm, readout):
    names = layout(arm)
    if (
        readout.names != (*names[:2], *live.TAPS)
        or readout.layers != live.DEFAULT_LAYERS
        or not isinstance(readout, live.GatedReadout)
        or readout.keys != names
    ):
        raise ValueError("Wrong streaming model for this listener")
    seal = pool.existing.previous.seal
    anchor = (
        seal.load_encoder("wide_delta") if arm == "gated" else seal.anchor_model(seal.job.design())
    )
    speech = live.GatedSpeech(*pool.model_for("wf"))
    return live.stream(anchor, speech, readout)


def reference_batch(arm, readout, domain, idx, sources):
    arrays, stamp = pool.combine(domain)
    if (
        stamp != sources
        or digest(fit.path_for(arm, domain)) != committed(pool.PRED)["arrays"][arm][domain]["sha"]
    ):
        raise ValueError("Batch sources or selections changed")
    xs = [
        sv.project(readout.bases[alias], arrays[name][idx], readout.power)
        for alias, name in zip(readout.names, layout(arm), strict=True)
    ]
    vectors = np.concatenate(xs, axis=1)
    return vectors, previous.baseline(vectors, readout.heads)


def check_lengths(row, baseline):
    for entry in (row, baseline):
        if not set(fit.DOMAINS).issubset(entry["corpora"]):
            raise ValueError("Missing replay domain")
    for key in fit.DOMAINS:
        ticks = row["corpora"][key]["ticks"]
        if not ticks or ticks != baseline["corpora"][key]["ticks"]:
            raise ValueError("Unmatched utterance order or tick counts")


def evaluate(readout, session, arm, domain, actors, sources, meta, identity):
    index = old.select(actors, CFG["verification"]["turns_per_actor"])
    if len(actors) != sources["rows"] or not len(index):
        raise ValueError("Listener panel changed")
    ref, expected = reference_batch(arm, readout, domain, index, sources)
    path = ROOT / arm / f"{domain}.npz"
    stamp = meta | {"arm": arm, "domain": domain, "positions": index.tolist()}
    with pool.audio.panel(domain) as groups:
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
                vector, score, times = previous.feed(session, pcm)
                scores.append(score)
                vectors.append(vector)
                traces.append(times)
            identity = previous.archive(path, stamp, np.stack(scores), np.stack(vectors), traces)
    actual, vectors, times = previous.read_trace(path, stamp, identity, lengths)
    return identity, (expected, actual, ref, vectors, times)


def validate():
    fit.design()
    if torch.get_num_threads() != protocol()["verification"]["threads"]:
        raise ValueError("Expected one CPU thread")
    return {
        "plan": sha(PLAN),
        "implementation": sha(Path("src/adaptive_s2s/gated_stream.py")),
        "runner": sha(Path("scripts/v6_gated_stream.py")),
        "fit": sha(pool.FIT),
        "predictions": sha(pool.PRED),
        "baseline": sha(previous.OUT),
        "earlier": previous.validate(),
        "selection": fit.signature(),
    }


def measure(arm, parts, frozen, meta, prior):
    readout = reader(arm)
    session = build(arm, readout).session() if prior is None else None
    groups, records = {}, {}
    trials, traces = [], []
    for domain in fit.DOMAINS:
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
    saved = committed(OUT) if verify else None
    earlier = committed(previous.OUT)
    meta = validate()
    frozen = committed(pool.PRED)
    parts = fit.prior.src.prior.panel(False)
    basis = pool.existing.study.ref.inputs(parts)
    if frozen["fit"] != meta["fit"] or any(frozen[k] != v for k, v in basis.items()):
        raise ValueError("Changed development selections or actors")
    result = {"inputs": meta, "arms": {}}
    for arm in CFG["arms"]:
        prior = None if saved is None else saved["arms"][arm]
        data = measure(arm, parts, frozen, meta, prior)
        check_lengths(data, earlier["arms"][BASE[arm]])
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
        if saved != result:
            raise ValueError("Different observation after restoring score traces")
    else:
        write_once(OUT, result)
    print(digest(OUT), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--verify", action="store_true")
    torch.set_num_threads(1)
    main(cli.parse_args().verify)
