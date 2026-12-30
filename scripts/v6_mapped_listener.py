from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import torch

from adaptive_s2s import gated_stream as live
from adaptive_s2s import mapped_listener as mapped
from adaptive_s2s import speaker_views as sv
from adaptive_s2s.affect_runtime import SAMPLES
from scripts import v6_deep_voice_stream as deep
from scripts import v6_gated_lineage as lineage
from scripts import v6_gated_stream as base
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed

ROOT = Path("out/encoder_v6/mapped")
WEIGHTS = ROOT / "listener.pt"
PLAN = deep.PLAN.with_name("mapped_listener_plan.json")
PLAN_SHA = "d84696a714e573971962871c92b5e70618dcd183f0d07e387dded2c0756f0010"
CFG = committed(PLAN)
LOCK = PLAN.with_name("mapped_listener_sources.json")
ARMS = tuple(CFG["order"])
DOMAINS = tuple(CFG["reference"]["unique_corpora"])
SEQUENCE = tuple(CFG["sequence"][1:-1])


def require(condition, message):
    if not condition:
        raise ValueError(message)


def receipt(stage):
    return PLAN.with_name(f"mapped_listener_{stage}.json")


def provenance():
    require(
        sha(PLAN) == PLAN_SHA and torch.get_num_threads() == 1,
        "Changed plan or CPU parallelism",
    )
    for manifest in (CFG, committed(LOCK)):
        for name, bound in manifest["pins"].items():
            require(sha(Path(name)) == bound, "Source mismatch: " + name)
    require(
        CFG["arms"] == {k: list(v) for k, v in mapped.LAYERS.items()}
        and CFG["reference"]["metrics"] == deep.protocol()["verification"]
        and deep.job.gpu.GEOMETRY == mapped.FULL
        and base.old.LIMITS == CFG["reference"]["metrics"]["limits"]
        and tuple(deep.fit.DOMAINS) == tuple(base.fit.DOMAINS) == DOMAINS,
        "Changed streaming contract",
    )
    return {"plan": PLAN_SHA, "source": sha(LOCK), "deployment": deep.validate()}


def chain(stage, source):
    parent = source["source"]
    records = {}
    for key in SEQUENCE[: SEQUENCE.index(stage)]:
        record = committed(receipt(key))
        require(
            record["parent"] == parent
            and record["source"] == source
            and record["stage"] == key,
            "Broken stage chain",
        )
        records[key] = record["result"]
        parent = sha(receipt(key))
    return parent, records


def verify_weights(expected, short):
    if short:
        original = live.GatedSpeech(*base.pool.model_for("wf"))
        field = "prefix"
    else:
        original = deep.waveform()
        field = "full"
    value = mapped.identity(original.state_dict())
    require(value == expected[field], "Native and exported weight digests differ")
    del original
    restored = mapped.load(WEIGHTS, expected, "gated" if short else "pair")
    require(mapped.identity(restored.state_dict()) == value, "Restored model differs")
    return {field: value, "parameters": sum(t.numel() for t in restored.parameters())}


def readout(arm):
    if arm == "pair":
        return deep.reader()
    if arm == "gated":
        return base.reader(arm)
    require(arm == "late", "Unknown listener")
    names = tuple(base.fit.ARMS[arm])
    trained = committed(base.pool.FIT)
    meta = trained["metadata"]
    model = trained["models"][arm]
    index = base.fit.chosen(model)
    require(
        names == ("small", "wide_delta", "wf8", "wf12", "wf16")
        and meta == base.fit.signature() | {"projection": meta["projection"]}
        and type(index) is int
        and 0 <= index < len(base.fit.CFG["exponents"]),
        "Changed late reader layout or projection",
    )
    bases = {
        k: deep.trace.basis(base.pool.ROOT / "pca" / f"{k}.npz", meta["projection"][k])
        for k in names
    }
    heads = base.fit.readers(arm, model, meta)
    return live.reader(
        names, bases, base.fit.CFG["exponents"][index], heads, mapped.LAYERS[arm]
    )


def listener(arm):
    if arm not in ARMS:
        raise ValueError("Unknown listener")
    source = provenance()
    _, records = chain(arm, source)
    speech = mapped.load(WEIGHTS, records["export"], arm)
    anchor = base.pool.existing.previous.seal.load_encoder("wide_delta")
    return live.stream(anchor, speech, readout(arm))


def wave_id(waves, lengths):
    h = hashlib.sha256()
    for value, n in zip(waves, lengths, strict=True):
        require(
            value.dtype == np.float32
            and n > 0
            and value.shape == (SAMPLES * n,)
            and np.isfinite(value).all(),
            "Invalid recording",
        )
        h.update(int(n).to_bytes(8, "little"))
        h.update(value.tobytes())
    return h.hexdigest()


def corpus(domain, actors):
    positions = base.old.select(actors, CFG["reference"]["metrics"]["turns_per_actor"])
    with deep.pool.audio.panel(domain) as groups:
        [(ready, (ids, ticks, load))] = groups
        require(
            not ready and len(ids) == len(actors) and len(positions),
            "Changed replay cohort",
        )
        lengths = [int(ticks[i]) for i in positions]
        waves = [load(i, i + 1)[0] for i in positions.tolist()]
    return {
        "positions": positions.tolist(),
        "ticks": lengths,
        "wave": wave_id(waves, lengths),
        "rows": len(actors),
    }, waves


def panel(source):
    parts = deep.fit.prior.src.prior.panel(False)
    lineage.require(
        lineage.deep(parts, source["deployment"]["fit"]), committed(deep.pool.PRED)
    )
    lineage.require({"inputs": source["deployment"]["earlier"]}, committed(base.OUT))
    return parts


def batch(arm, domain, idx, head):
    if arm == "pair":
        return deep.reference(
            domain, idx, committed(deep.pool.PRED)["sources"][domain], head
        )
    frozen = committed(base.pool.PRED)
    if arm == "gated":
        return base.reference_batch(arm, head, domain, idx, frozen["sources"][domain])
    arrays, stamp = base.pool.combine(domain)
    require(
        stamp == frozen["sources"][domain]
        and digest(base.fit.path_for(arm, domain))
        == frozen["arrays"][arm][domain]["sha"],
        "Changed batch inputs",
    )
    values = np.concatenate(
        [
            sv.project(head.bases[k], arrays[name][idx], head.power)
            for k, name in zip(head.names, base.fit.ARMS[arm], strict=True)
        ],
        axis=1,
    )
    return values, deep.trace.baseline(values, head.heads)


def batch_id(vectors, scores):
    n = len(vectors)
    require(
        n > 0
        and vectors.shape == (n, 960)
        and scores.shape == (n, 3, 8)
        and all(
            v.dtype == np.float32 and np.isfinite(v).all() for v in (vectors, scores)
        ),
        "Invalid reference",
    )
    return {
        "vectors": hashlib.sha256(vectors.tobytes()).hexdigest(),
        "scores": hashlib.sha256(scores.tobytes()).hexdigest(),
    }


def references(source):
    parts = panel(source)
    selected = {d: corpus(d, parts[d]["actors"])[0] for d in DOMAINS}
    prior = committed(base.OUT)["arms"]["gated"]
    base.check_lengths({"corpora": selected}, prior)
    ticks = [n for domain in selected.values() for n in domain["ticks"]]
    require(
        len(ticks) == CFG["reference"]["turns"]
        and sum(ticks) == CFG["reference"]["ticks"],
        "Incorrect replay extent",
    )
    hashes = {}
    for arm in ARMS:
        reader = readout(arm)
        hashes[arm] = {
            d: batch_id(*batch(arm, d, np.array(selected[d]["positions"]), reader))
            for d in DOMAINS
        }
    return {"panel": selected, "hashes": hashes}


def begin(arm, source):
    folder = ROOT / arm
    folder.mkdir(mode=0o700)
    write_once(folder / "start.json", {"arm": arm, "references": source})


def stamp(arm, domain, reference):
    return {"arm": arm, "domain": domain, "references": reference, "plan": PLAN_SHA}


def capture(arm, source, records):
    parts = panel(source)
    observed = {d: corpus(d, parts[d]["actors"]) for d in DOMAINS}
    frozen = records["references"]["panel"]
    require({d: x[0] for d, x in observed.items()} == frozen, "Changed selected PCM")
    reference = sha(receipt("references"))
    model = listener(arm)
    session = model.session()
    begin(arm, reference)
    traces = {}
    for d, (selection, waves) in observed.items():
        lookup = dict(zip(selection["positions"], waves, strict=True))
        lengths = dict(zip(selection["positions"], selection["ticks"], strict=True))
        traces[d] = deep.capture(
            ROOT / arm / f"{d}.npz",
            stamp(arm, d, reference),
            session,
            np.array(selection["positions"]),
            lengths,
            lambda i, j, lookup=lookup: [lookup[i]],
        )
        print(arm, d, "captured", sum(selection["ticks"]), flush=True)
    return {"traces": traces, "start": digest(ROOT / arm / "start.json")}


def summary(case):
    require(
        case[2].shape == (len(case[4]), 960)
        and all(t > 0 for track in case[4] for t in track),
        "Invalid time or width",
    )
    result = base.old.summarize(*case)
    result["pass"] = (
        result["pass"] and result["time"]["p95"] < CFG["limits"]["p95_ms_strict"]
    )
    return result


def matches(control, prior):
    return control["corpora"].keys() == prior["corpora"].keys() and all(
        report["sha"] == prior["corpora"][d]["sha"]
        and report["ticks"] == prior["corpora"][d]["ticks"]
        for d, report in control["corpora"].items()
    )


def merge(cases):
    arrays = [
        np.concatenate(values)
        for values in zip(*(case[:4] for case in cases), strict=True)
    ]
    return (*arrays, [track for case in cases for track in case[-1]])


def evaluate(arm, records):
    require(
        digest(ROOT / arm / "start.json") == records[arm]["start"],
        "Changed observation marker",
    )
    reader = readout(arm)
    frozen = records["references"]
    cases = {}
    for domain in DOMAINS:
        row = frozen["panel"][domain]
        ref, expected = batch(arm, domain, np.array(row["positions"]), reader)
        require(
            batch_id(ref, expected) == frozen["hashes"][arm][domain],
            "Changed benchmark reference",
        )
        actual, vectors, times = deep.trace.read_trace(
            ROOT / arm / f"{domain}.npz",
            stamp(arm, domain, sha(receipt("references"))),
            records[arm]["traces"][domain],
            row["ticks"],
        )
        cases[domain] = expected, actual, ref, vectors, times
    cases["all"] = merge(list(cases.values()))
    result = {"corpora": {k: summary(case) for k, case in cases.items()}}
    prior = committed(base.OUT)["arms"]["gated"]
    base.check_lengths(result, prior)
    return result


def run_stage(stage, source, records):
    if stage == "export":
        ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
        return mapped.export(WEIGHTS, deep.waveform())
    if stage in ("verify_export", "verify_prefix"):
        return verify_weights(records["export"], stage == "verify_prefix")
    if stage == "references":
        return references(source)
    if stage == "verify_references":
        require(records["references"] == references(source), "Failed benchmark replay")
        return {"verified": sha(receipt("references"))}
    if stage in ARMS:
        return capture(stage, source, records)
    require(
        stage == "score" and mapped.digest(WEIGHTS) == records["export"]["sha256"],
        "Missing checkpoint",
    )
    rows = {arm: evaluate(arm, records) for arm in ARMS}
    exact = matches(rows["gated"], committed(base.OUT)["arms"]["gated"])
    return {
        "arms": rows,
        "gated_exact": exact,
        "primary_pass": exact and rows["pair"]["corpora"]["all"]["pass"],
    }


def run(command):
    stage = "score" if command == "verify" else command
    source = provenance()
    parent, records = chain(stage, source)
    path = receipt(stage)
    if command != "verify" and path.exists():
        raise FileExistsError(path)
    result = run_stage(stage, source, records)
    record = {"stage": stage, "source": source, "parent": parent, "result": result}
    require(source == provenance(), "Source changed while running")
    if command == "verify":
        require(record == committed(path), "Different verdict")
    else:
        write_once(path, record)
    print(command, digest(path), flush=True)
    if stage == "score":
        for arm, info in result["arms"].items():
            row = info["corpora"]["all"]
            print(
                arm,
                row["pass"],
                row["top1"],
                row["time"]["p95"],
                row["time"]["misses"],
                flush=True,
            )


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=(*SEQUENCE, "verify"))
    run(parser.parse_args().stage)
