from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import resource
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import numpy as np

PLAN = Path("experiments/decode/turn_kv/protocol.json")
OUTPUT = Path("out/decode/turn_kv")
SAMPLES = 1280
CAPACITY = 375
DEADLINE = 80_000_000


class InvalidObservation(ValueError):
    pass


@dataclass(frozen=True)
class Clip:
    domain: str
    index: int
    pcm: np.ndarray
    reference: tuple[str, str] | None


def require(ok, reason):
    if not ok:
        raise InvalidObservation(reason)


def fingerprint(*arrays):
    h = hashlib.sha256()
    for x in arrays:
        a = np.ascontiguousarray(x)
        require(a.dtype == np.float32 and a.size and np.isfinite(a).all(), "Invalid f32 data")
        h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def synthetic(spec):
    cfg = spec["synthetic"]
    rng = np.random.default_rng(cfg["seed"])
    wave = rng.standard_normal(CAPACITY * SAMPLES, dtype=np.float32) * np.float32(cfg["scale"])
    return Clip("synthetic", 0, wave, None)


def check_prior(prior, meta, name, cohort, limits):
    require(prior["inputs"] == meta and name in prior["arms"], "Unmatched prior timing")
    trial = prior["arms"][name]
    require(set(trial["records"]) == set(cohort), "Missing prior traces")
    expected = cohort | {"all": [n for lengths in cohort.values() for n in lengths]}
    require(set(trial["corpora"]) == set(expected), "Changed timing cohorts")
    for domain, lengths in expected.items():
        row = trial["corpora"][domain]
        require(
            row["pass"] is True
            and row["ticks"] == lengths
            and row["turns"] == len(lengths)
            and row["comparisons"] == 3 * len(lengths)
            and row["time"]["ticks"] == sum(lengths)
            and 0 < row["time"]["p95"] <= limits["p95_ms"]
            and 0 <= row["score_max_error"] <= limits["score_max_error"]
            and 0 <= row["vector_mean_error"] <= limits["vector_mean_error"]
            and limits["top_label_agreement"] <= row["top1"] / row["comparisons"] <= 1,
            f"Unqualified prior {name} {domain}",
        )
    return trial


def recorded(study, trial, meta, parts, evidence, cohort):
    from scripts import v6_gated_stream as gated

    name = study.CFG["primary"]
    root = study.ROOT / "gated" if name == "gated" else study.ROOT
    for domain, lengths in cohort.items():
        actors = parts[domain]["actors"]
        ids = gated.old.select(actors, 10).tolist()
        require(len(actors) == evidence["sources"][domain]["rows"], "Changed actor panel")
        stamp = meta | {"arm": name, "domain": domain, "positions": ids}
        scores, vectors, _ = gated.previous.read_trace(
            root / f"{domain}.npz", stamp, trial["records"][domain], lengths
        )
        known = trial["corpora"][domain]["sha"]
        require(
            fingerprint(scores) == known["stream"] and fingerprint(vectors) == known["live_vectors"],
            "Prior outputs differ from committed measurements",
        )
        with study.pool.audio.panel(domain) as groups:
            [(cached, (names, ticks, load))] = groups
            require(
                not cached and len(names) == len(actors) and [int(ticks[i]) for i in ids] == lengths,
                "Changed recorded inputs",
            )
            for j, i in enumerate(ids):
                [pcm] = load(i, i + 1)
                require(pcm.shape == (lengths[j] * SAMPLES,), "Unexpected recording length")
                ref = fingerprint(scores[j]), fingerprint(vectors[j])
                yield Clip(domain, i, pcm, ref)


def clocks():
    return time.perf_counter_ns(), time.process_time_ns()


def elapsed(start, end):
    return {"wall_ns": end[0] - start[0], "cpu_ns": end[1] - start[1]}


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def build(study, branch):
    from torch import nn

    from adaptive_s2s.gated_stream import GatedSpeech, stream
    from adaptive_s2s.turn_kv import cached_selection

    class CachedSpeech(GatedSpeech):
        def __init__(self, wave):
            nn.Module.__init__(self)
            self.stem = wave.stem
            self.context = cached_selection(wave.context, max_ticks=CAPACITY)

    start = clocks()
    if study.CFG["primary"] == "gated":
        stock = study.build("gated", study.reader("gated"))
    else:
        stock = study.build(study.reader())
    loaded = clocks()
    cached = stream(stock.anchor, CachedSpeech(stock.wave), stock.reader)
    ready = clocks()
    trunk = cached.wave.context.trunk
    require(
        list(stock.wave.layers) == branch["selected"]
        and trunk.max_kv_bytes == branch["kv_bytes"]["375"]
        and trunk.blocks is stock.wave.context.trunk.blocks,
        "Wrong shared listener",
    )
    return {"A": stock, "B": cached}, {
        "stock_load": elapsed(start, loaded),
        "cached_wrapper": elapsed(loaded, ready),
        "relative_table_bytes": trunk._relative.nbytes,
        "peak_rss_bytes": peak(),
    }


def prepare(arm):
    import torch

    from scripts import v6_gated_timing as timing

    require(sys.platform == "darwin" and platform.machine() == "arm64", "Expected Apple Silicon")
    require(torch.get_num_threads() == torch.get_num_interop_threads() == 1, "Expected CPU1")
    spec = timing.committed(PLAN)
    require(all(os.environ.get(k) == "1" for k in spec["thread_env"]), "Expected one BLAS thread")
    design = timing.committed(PLAN.with_name("design.json"))
    files = design["git_blobs"] | spec["git_blobs"]
    if arm == "gated":
        files = {k: v for k, v in files.items() if "deep_voice" not in k}
    observed = subprocess.check_output(["git", "hash-object", "--", *files], text=True)
    require(observed.splitlines() == list(files.values()), "Changed benchmark sources")
    study = timing.replay
    prior = timing.committed(study.OUT)
    meta = timing.validate()
    cohort = spec["real_ticks"]
    limits = study.CFG["verification"]["limits"]
    require(
        list(cohort) == study.CFG["verification"]["corpora"]
        and [len(t) for t in cohort.values()] == [10, 10, 2]
        and sum(map(sum, cohort.values())) == 952,
        "Different registered benchmark",
    )
    trial = check_prior(prior, meta, "gated", cohort, limits)
    study.check_lengths(trial, timing.committed(study.previous.OUT)["arms"]["wide"])
    parts = study.fit.prior.src.prior.panel(False)
    expected = timing.lineage.gated(parts)
    if arm == "deep":
        from scripts import v6_deep_voice_stream as deep

        study = deep
        prior = timing.committed(study.OUT)
        timing.lineage.require({"earlier": meta}, prior["inputs"])
        meta = study.validate()
        study.pool.check.accepted()
        selected = check_prior(prior, meta, "pair", cohort, limits)
        timing.replay.check_lengths(selected, trial)
        trial = selected
        expected = timing.lineage.deep(parts, meta["fit"])
    evidence = timing.committed(study.pool.PRED)
    timing.lineage.require(expected, evidence)
    clips = list(recorded(study, trial, meta, parts, evidence, cohort)) + [synthetic(spec)]
    identity = {
        "arm": arm,
        "protocol": timing.sha(PLAN),
        "source": timing.sha(Path("scripts/v6_turn_kv_bench.py")),
        "prior": timing.sha(study.OUT),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
    }
    return identity, clips, lambda: build(study, design["branches"][study.CFG["primary"]])


def schedule(clips):
    count = 0
    for clip in clips:
        require(
            clip.pcm.ndim == 1 and 0 < clip.pcm.size <= CAPACITY * SAMPLES
            and (clip.reference is None) == (clip.domain == "synthetic"),
            "Invalid turn",
        )
        pieces = clip.pcm.reshape(-1, SAMPLES)
        for tick, piece in enumerate(pieces):
            tag = {
                "domain": clip.domain,
                "index": clip.index,
                "tick": tick,
                "order": "BA" if count % 2 else "AB",
                "pcm": fingerprint(piece),
            }
            yield tag, piece, tick + 1 == len(pieces), clip.reference
            count += 1


def storage_bytes(turn, side, tick):
    state = turn.wave_cache.context
    require(state.offset == 4 * (tick + 1), "K/V cursor drift")
    layers = state.layers if side == "A" else state._lease.layers
    storage = (tensor.untyped_storage() for layer in layers for tensor in layer)
    return sum({s.data_ptr(): s.nbytes() for s in storage}.values())


def measure(clips, models, now=clocks, rss=peak, progress=None):
    domain = None
    for tag, piece, last, _ in schedule(clips):
        if progress is not None:
            progress.update(tag, side=None, completed={})
        if domain != tag["domain"]:
            domain = tag["domain"]
            sessions = {k: model.session() for k, model in models.items()}
        if tag["tick"] == 0:
            turns = {}
        chunks = {k: piece.copy() for k in "AB"}
        scores = {}
        row = tag.copy()
        for side in tag["order"]:
            if progress is not None:
                progress["side"] = side
            start = now()
            if not tag["tick"]:
                turns[side] = sessions[side].stream()
            turns[side].push(chunks[side])
            scores[side] = sessions[side].commit(turns[side]) if last else turns[side].scores()
            row[side] = elapsed(start, now())
            if progress is not None:
                progress["completed"][side] = row[side].copy()
        for side in "AB":
            if progress is not None:
                progress["side"] = side
            vector = turns[side].vector()
            require(scores[side].shape == (3, 8) and vector.ndim == 1, "Changed output shape")
            row[side].update(
                pcm=fingerprint(chunks[side]),
                scores=fingerprint(scores[side]),
                vector=fingerprint(vector),
                kv_bytes=storage_bytes(turns[side], side, tag["tick"]),
            )
            if last:
                bridge = turns[side].bridge_ticks()
                count = 1 + tag["tick"]
                require(
                    [x.shape for x in bridge] == [(count, 8), (count,), (count,)],
                    "Changed bridge shape",
                )
                row[side]["bridge"] = fingerprint(*bridge)
        if progress is not None:
            progress["side"] = None
        row["peak_rss_bytes"] = rss()
        yield row


def distribution(values):
    ordered = sorted(values)
    n = len(ordered)
    return {
        "ticks": n,
        "p50_ms": median(ordered) / 1e6,
        "p95_ms": ordered[math.ceil(0.95 * n) - 1] / 1e6,
        "max_ms": ordered[-1] / 1e6,
    }


def statistics_for(rows, key):
    if not rows:
        return None
    times = [r[key]["wall_ns"] for r in rows]
    latency = distribution(times)
    return latency | {
        "misses": sum(t > DEADLINE for t in times),
        "p95_within_deadline": latency["p95_ms"] <= DEADLINE / 1e6,
        "overrun_ms": sum(max(t - DEADLINE, 0) for t in times) / 1e6,
        "wall_ms": sum(times) / 1e6,
        "cpu_ms": sum(r[key]["cpu_ns"] for r in rows) / 1e6,
    }


def summarize(rows):
    first = [r for r in rows if r["tick"] == 0]
    late = [r for r in rows if r["tick"] >= 32]
    long_context = [r for r in rows if r["tick"] >= 187]
    quarter = max(1, len(rows) // 4)
    result = {"ticks": len(rows), "turns": len(first)}
    result["exact"] = {
        "scores_and_vectors": len(rows),
        "bridge_turns": len(first),
        "sealed_turns": sum(r["domain"] != "synthetic" for r in first),
    }
    for side, name in (("A", "stock"), ("B", "cached")):
        times = [r[side]["wall_ns"] for r in rows]
        drift = median(times[-quarter:]) - median(times[:quarter])
        result[name] = {
            "all": statistics_for(rows, side),
            "first": statistics_for(first, side),
            "after_32": statistics_for(late, side),
            "after_187": statistics_for(long_context, side),
            "max_kv_bytes": max(r[side]["kv_bytes"] for r in rows),
            "drift_p50_ms": drift / 1e6,
        }
    pairs = [(r["A"]["wall_ns"], r["B"]["wall_ns"]) for r in rows]
    result["paired"] = {
        "cached_minus_stock": distribution([b - a for a, b in pairs]),
        "new_misses": sum(a <= DEADLINE < b for a, b in pairs),
        "saved_misses": sum(b <= DEADLINE < a for a, b in pairs),
        "faster": sum(b < a for a, b in pairs),
    }
    for order in ("AB", "BA"):
        values = [r["B"]["wall_ns"] - r["A"]["wall_ns"] for r in rows if r["order"] == order]
        result["paired"][order] = distribution(values) if values else None
    return result


def replay(clips, rows):
    groups = {"recorded": [], "synthetic": []}
    maximum = 0
    unit = None
    for (tag, _, last, ref), row in zip(schedule(clips), rows, strict=True):
        require(all(row[k] == v for k, v in tag.items()), "Different order or input")
        a, b = row["A"], row["B"]
        for side in (a, b):
            require(side["pcm"] == tag["pcm"], "Modified PCM")
            for field in ("wall_ns", "cpu_ns", "kv_bytes"):
                require(type(side[field]) is int and side[field] > 0, "Invalid timing or capacity")
        unit = unit or a["kv_bytes"]
        require(
            a["kv_bytes"] == unit * (1 + tag["tick"]) and b["kv_bytes"] == unit * CAPACITY,
            "Unexpected K/V storage",
        )
        for key in (("scores", "vector", "bridge") if last else ("scores", "vector")):
            require(len(a[key]) == 64 and a[key] == b[key], f"Different listener {key}")
        if last and ref is not None:
            require((a["scores"], a["vector"]) == ref, "Changed sealed listener output")
        require(type(row["peak_rss_bytes"]) is int and row["peak_rss_bytes"] > 0, "Invalid RSS")
        maximum = max(maximum, row["peak_rss_bytes"])
        groups["synthetic" if ref is None else "recorded"].append(row)
    return {name: summarize(group) for name, group in groups.items()} | {"peak_rss_bytes": maximum}


def save(path, value):
    with path.open("x") as handle:
        json.dump(value, handle, allow_nan=False, indent=2)
        handle.write("\n")


def capture(handle, rows):
    for row in rows:
        handle.write(json.dumps(row, allow_nan=False) + "\n")
        yield row


def run(root, arm, verify, prepare_inputs=prepare, now=clocks, rss=peak):
    require(arm in ("gated", "deep"), "Unknown benchmark arm")
    ticks = root / "ticks.jsonl"
    setup = root / "setup.json"
    summary = root / "summary.json"
    failure = root / "failure.json"
    if not verify:
        root.mkdir(parents=True, exist_ok=False)
    progress = {"arm": arm, "phase": "inputs"}
    try:
        require(not failure.exists(), "Interrupted attempt")
        identity, clips, factory = prepare_inputs(arm)
        if verify:
            with ticks.open() as handle:
                metrics = replay(clips, map(json.loads, handle))
        else:
            progress["inputs"] = identity
            progress["phase"] = "build"
            models, costs = factory()
            save(setup, costs)
            progress["phase"] = "measurement"
            with ticks.open("x", buffering=1) as handle:
                stream = measure(clips, models, now, rss, progress)
                metrics = replay(clips, capture(handle, stream))
        result = {
            "inputs": identity,
            "setup": json.loads(setup.read_bytes()),
            "ticks_sha256": hashlib.sha256(ticks.read_bytes()).hexdigest(),
            **metrics,
        }
        if verify:
            require(json.loads(summary.read_bytes()) == result, "Changed benchmark receipt")
        else:
            save(summary, result)
        return result
    except BaseException as exc:
        if not verify:
            if isinstance(exc, InvalidObservation):
                progress["reason"] = str(exc)
            save(failure, progress | {"error": type(exc).__name__})
        raise


if __name__ == "__main__":
    import torch

    cli = argparse.ArgumentParser()
    cli.add_argument("--arm", choices=("gated", "deep"), required=True)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(json.dumps(run(OUTPUT / args.arm, args.arm, args.verify), allow_nan=False), flush=True)
