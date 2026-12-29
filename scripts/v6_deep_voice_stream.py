from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from adaptive_s2s import gated_stream as live
from adaptive_s2s import speaker_views as sv
from adaptive_s2s.affect_runtime import SAMPLES
from scripts import v6_deep_voice_reader as fit
from scripts import v6_gated_lineage as lineage
from scripts import v6_gated_stream as baseline
from scripts import v6_gated_timing as timing
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed

pool = fit.pool
job = pool.job
trace = baseline.previous
PLAN = pool.SPEC.with_name("deep_stream_plan.json")
CFG = json.loads(PLAN.read_bytes())
OUT = PLAN.with_name("deep_stream_test.json")
ROOT = pool.ROOT / "stream"
ARM = "pair"
LAYERS = (8, 16, 24)
BRANCHES = ("small", "wide_delta", "wf8", "wf16", "wf24")


def protocol():
    previous = baseline.protocol()
    if (
        committed(PLAN) != CFG
        or CFG["arms"] != [ARM]
        or CFG["primary"] != ARM
        or tuple(CFG["layers"]) != LAYERS
        or list(job.gpu.GEOMETRY.taps) != [8, 16, 20, 24]
        or CFG["verification"] != previous["verification"]
        or CFG["hypotheses"] != previous["hypotheses"]
        or CFG["properties"]["history"] != previous["properties"]["history"]
        or CFG["properties"]["order"] != fit.ARMS[ARM]
        or fit.ARMS[ARM] != [*BRANCHES[:-1], "pair24"]
        or not CFG["no_default"]
    ):
        raise ValueError("Mismatched deep speaker protocol")
    return CFG


def aliases(bases):
    keys = tuple(fit.ARMS[ARM])
    if set(bases) != set(keys) or len(keys) != len(BRANCHES):
        raise ValueError("Missing selected layer projection")
    return {name: bases[source] for name, source in zip(BRANCHES, keys, strict=True)}


def reader():
    protocol()
    trained = committed(pool.FIT)
    info = trained["models"][ARM]
    meta = trained["metadata"]
    if meta != fit.signature() | {"projection": meta["projection"]} or set(
        meta["projection"]
    ) != set(pool.WIDTHS):
        raise ValueError("Changed deep voice training signature")
    power = fit.CFG["exponents"][fit.baseline.chosen(info)]
    bases = {}
    for key in fit.ARMS[ARM]:
        root = pool.prior.ROOT if key in pool.REUSED else pool.ROOT
        bases[key] = trace.basis(root / "pca" / f"{key}.npz", meta["projection"][key])
    return live.reader(BRANCHES, aliases(bases), power, fit.readers(ARM, info, meta), LAYERS)


def waveform():
    folder = job.frozen()
    base = job.data.prior.frozen()
    evidence = pool.check.accepted()
    if digest(base) != evidence["prefix"] or sha(job.FIT) != evidence["fit"]:
        raise ValueError("Model differs from the streaming checks")
    state = pool.check.proof.pretrained()
    teacher = pool.wave.GatedContext.from_ssl(state, job.gpu.GEOMETRY)
    stem = pool.check.proof.stem(state)
    del state
    low = torch.load(base, map_location="cpu", weights_only=True)
    high = torch.load(folder / f"{ARM}.pt", map_location="cpu", weights_only=True)
    context = pool.deep.extend(teacher, low, 16)
    pool.wave.load_adaptation(context, high)
    del teacher, low, high
    return directional_speech(stem, pool.wave.merge(context))


def directional_speech(stem, context):
    speech = live.GatedSpeech(stem, context, LAYERS)
    speech.context = pool.vectors.Selection(context)
    return speech.eval()


def build(readout):
    if (
        not isinstance(readout, live.GatedReadout)
        or readout.layers != LAYERS
        or readout.keys != BRANCHES
    ):
        raise ValueError("Reader and selected speech layers differ")
    speech = waveform()
    return live.stream(
        pool.prior.existing.previous.seal.load_encoder("wide_delta"), speech, readout
    )


@torch.inference_mode()
def reference(domain, index, source, head):
    features, receipt = pool.combine(domain)
    if (
        source != receipt
        or digest(fit.path_for(ARM, domain)) != committed(pool.PRED)["arrays"][ARM][domain]["sha"]
    ):
        raise ValueError("Deep feature or prediction provenance mismatch")
    columns = [
        sv.project(head.bases[key], features[name][index], head.power)
        for key, name in zip(head.names, fit.ARMS[ARM], strict=True)
    ]
    x = np.concatenate(columns, axis=1)
    return x, trace.baseline(x, head.heads)


def capture(path, stamp, session, index, ticks, load):
    if path.exists() or path.with_suffix(".json").exists():
        raise ValueError("Observations already exist")
    session.reset()
    vectors, scores, traces = [], [], []
    for i in index.tolist():
        [pcm] = load(i, i + 1)
        if len(pcm) != SAMPLES * int(ticks[i]):
            raise ValueError("Different waveform extent")
        vector, score, times = trace.feed(session, pcm)
        vectors.append(vector)
        scores.append(score)
        traces.append(times)
    return trace.archive(path, stamp, np.stack(scores), np.stack(vectors), traces)


def replay(domain, actors, source, head, session, meta, saved):
    index = baseline.old.select(actors, CFG["verification"]["turns_per_actor"])
    if source["rows"] != len(actors) or not len(index):
        raise ValueError("Listener cohort changed")
    x, expected = reference(domain, index, source, head)
    path = ROOT / f"{domain}.npz"
    stamp = meta | {"arm": ARM, "domain": domain, "positions": index.tolist()}
    with pool.audio.panel(domain) as groups:
        [(cached, (ids, ticks, load))] = groups
        if cached or len(ids) != len(actors):
            raise ValueError("Expected recorded speech")
        lengths = [int(ticks[i]) for i in index]
        if session is not None:
            saved = capture(path, stamp, session, index, ticks, load)
        elif not saved:
            raise ValueError("Missing timing receipt")
    actual, vectors, times = trace.read_trace(path, stamp, saved, lengths)
    return saved, (expected, actual, x, vectors, times)


def validate():
    fit.design()
    if torch.get_num_threads() != protocol()["verification"]["threads"]:
        raise ValueError("Expected one CPU thread")
    return {
        "plan": sha(PLAN),
        "implementation": sha(Path("src/adaptive_s2s/deep_voice.py")),
        "directions": sha(pool.check.CORE),
        "fidelity": sha(pool.check.CHECK),
        "runner": sha(Path("scripts/v6_deep_voice_stream.py")),
        "fit": sha(pool.FIT),
        "predictions": sha(pool.PRED),
        "baseline": sha(baseline.OUT),
        "earlier": timing.validate(),
        "selection": fit.signature(),
    }


def run(verify):
    if not verify and (OUT.exists() or ROOT.exists()):
        raise ValueError("Refuse to repeat an existing observation")
    meta = validate()
    saved = committed(OUT) if verify else None
    prior = committed(baseline.OUT)
    panel = fit.prior.src.prior.panel(False)
    evidence = committed(pool.PRED)
    lineage.require(lineage.deep(panel, meta["fit"]), evidence)
    lineage.require({"inputs": meta["earlier"]}, prior)
    head = reader()
    session = None if verify else build(head).session()
    observations = []
    trials = []
    groups = {}
    records = {}
    for d in fit.DOMAINS:
        known = saved["arms"][ARM]["records"][d] if verify else None
        records[d], values = replay(
            d, panel[d]["actors"], evidence["sources"][d], head, session, meta, known
        )
        groups[d] = baseline.old.summarize(*values)
        trials.append(values[:4])
        observations.extend(values[4])
        print(d, groups[d]["ticks"], groups[d]["time"]["p95"], flush=True)
    merged = [np.concatenate(xs) for xs in zip(*trials, strict=True)]
    groups["all"] = baseline.old.summarize(*merged, observations)
    summary = {"corpora": groups, "records": records}
    baseline.check_lengths(summary, prior["arms"]["gated"])
    result = {"inputs": meta, "arms": {ARM: summary}}
    if meta != validate() or (verify and result != saved):
        raise ValueError("Changed streaming measurements or model")
    if not verify:
        write_once(OUT, result)
    final = groups["all"]
    print(
        ARM,
        final["pass"],
        final["top1"],
        final["score_max_error"],
        final["time"]["p95"],
        digest(OUT),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    torch.set_num_threads(1)
    run(parser.parse_args().verify)
