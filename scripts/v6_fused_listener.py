import argparse
import time
from pathlib import Path

import numpy as np
import torch

from adaptive_s2s.affect_runtime import SAMPLES, load_model
from adaptive_s2s.fused_listener import FusedListener, ListenerSession, Readout
from scripts import v6_chunk_listener as study
from scripts import v6_chunk_runtime as runtime
from scripts import v6_reference_fit as fit
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed

PLAN = study.job.PLAN.with_name("fused_listener_plan.json")
OUT = PLAN.with_name("fused_listener_test.json")
ARM = "adapted_fused"
ANCHOR = "guided_medium232"
CFG = committed(PLAN)
LIMITS = CFG["verification"]["limits"]


def select(actors, count):
    if actors.ndim != 1 or not len(actors) or count <= 0:
        raise ValueError("Expected speakers in clip order")
    return np.flatnonzero(actors == actors[0])[:count]


def baseline(values, heads):
    history = np.full((len(values), fit.HISTORY), -1, dtype=np.int32)
    for i, row in enumerate(history):
        prior = np.arange(max(0, i - fit.HISTORY), i)
        row[: len(prior)] = prior
    scores = []
    for r in heads:
        trial = fit.Fitted(r.mean, r.std, r.head, {"inverse_temperature": r.temperature_scale})
        scores.append(fit.predict(trial, values, history).numpy())
    return np.stack(scores, axis=1)


def compare(target, live, ref, actual, milliseconds):
    if (
        target.ndim != 3
        or target.shape != live.shape
        or target.shape[1:] != (3, 8)
        or ref.ndim != 2
        or ref.shape != actual.shape
        or not ref.size
        or len(ref) != len(live)
        or any(
            x.dtype != np.float32 or not np.isfinite(x).all() for x in (target, live, ref, actual)
        )
    ):
        raise ValueError("Unexpected predictions or feature vectors")
    timing = runtime.summary(milliseconds, CFG["deadline_ms"])
    matches = target.argmax(axis=2) == live.argmax(axis=2)
    gap = np.abs(target - live)
    err = np.abs(ref - actual)
    ok = (
        gap.max() <= LIMITS["score_max_error"]
        and err.mean() <= LIMITS["vector_mean_error"]
        and matches.mean() >= LIMITS["top_label_agreement"]
        and timing["p95"] <= LIMITS["p95_ms"]
    )
    return {
        "comparisons": matches.size,
        "top1": int(matches.sum()),
        "top1_by_head": matches.sum(axis=0).tolist(),
        "turns": len(ref),
        "score_max_error": float(gap.max()),
        "score_mean_error": float(gap.mean()),
        "vector_mean_error": float(err.mean()),
        "vector_max_error": float(err.max()),
        "pass": bool(ok),
        "time": timing,
        "sha": {
            k: study.src.array_hash(v)
            for k, v in (
                ("batched", target),
                ("stream", live),
                ("reference_vectors", ref),
                ("live_vectors", actual),
            )
        },
    }


def feed(session, pcm, now=time.perf_counter_ns):
    if pcm.ndim != 1 or not len(pcm) or len(pcm) % SAMPLES or pcm.dtype != np.float32:
        raise ValueError("Expected a complete float32 turn")
    times = []
    blocks = pcm.reshape(-1, SAMPLES)
    for i, block in enumerate(blocks):
        start = now()
        if i == 0:
            turn = session.model.stream()
        turn.push(block)
        scores = session.commit(turn) if i + 1 == len(blocks) else session.score(turn)
        times.append((now() - start) / 1e6)
    return turn.vector(), scores.numpy(), times


def check_replay(previous, observed):
    def immutable(record):
        return {
            **record,
            "corpora": {
                name: {k: v for k, v in data.items() if k not in ("time", "pass")}
                for name, data in record["corpora"].items()
            },
        }

    if immutable(previous) != immutable(observed):
        raise ValueError("Changed listener inputs or replayed results")


def relative_heads(selected):
    locked = selected["heads"][ARM]
    if study.stamp(ARM, study.bank.DEV) != locked["inputs"]:
        raise ValueError("Development data changed")
    heads = []
    for i, seed in enumerate(fit.CFG["seeds"]):
        path, meta = study.case(ARM, seed, "relative", locked["inputs"])
        entry = locked["cases"]["relative"][i]
        r = fit.restore(path, meta, "relative")
        if digest(path) != entry["file"] or r.stats != entry["metrics"]:
            raise ValueError("Listener weights changed")
        heads.append(Readout(r.head, r.mean, r.std, r.stats["inverse_temperature"]))
    if len(heads) != 3:
        raise ValueError("Need all three readouts")
    return heads


def build():
    expected = study.src.extraction(ANCHOR)["checkpoint"]
    path = study.src.resolution.language.checkpoint(ANCHOR)
    if digest(path) != expected:
        raise ValueError("Speech checkpoint differs")
    anchor = load_model(torch.load(path, map_location="cpu", weights_only=True))
    model = FusedListener(anchor, runtime.build(True))
    if model.width != 1088:
        raise ValueError("Unexpected bridge size")
    return model


def evaluate(session, domain, actors, record, device):
    index = select(actors, CFG["verification"]["turns_per_actor"])
    if (
        study.stamp(ARM, domain) != record["inputs"]
        or digest(study.scores_path(ARM, domain)) != record["sha"]
    ):
        raise ValueError("Changed listener evidence")
    vectors, backend = study.vectors(ARM, domain)
    if len(vectors) != len(actors) or backend != device:
        raise ValueError("Features do not match the reference split")
    ref = vectors[index]
    expected = baseline(ref, session.heads)
    actual = []
    logits = []
    traces = []
    session.reset()
    with study.bank.panel(domain) as groups:
        [(ready, (ids, ticks, load))] = groups
        if ready or len(ids) != len(actors):
            raise ValueError("Expected recorded speech")
        for row in index.tolist():
            [pcm] = load(row, row + 1)
            if len(pcm) != SAMPLES * ticks[row]:
                raise ValueError("Clip duration changed")
            vector, scores, times = feed(session, pcm)
            traces.append(times)
            actual.append(vector)
            logits.append(scores)
    data = (expected, np.stack(logits), ref, np.stack(actual), traces)
    return data


def summarize(expected, actual, ref, vector, traces):
    times = [t for turn in traces for t in turn]
    if len(traces) != len(ref) or not all(traces):
        raise ValueError("Missing turn latencies")
    info = compare(expected, actual, ref, vector, times)
    info["ticks"] = [len(t) for t in traces]
    full = [t for turn in traces for t in turn[32:]]
    info["time"]["first"] = runtime.summary([turn[0] for turn in traces], CFG["deadline_ms"])
    info["time"]["after_32"] = runtime.summary(full, CFG["deadline_ms"]) if full else None
    return info


def validate():
    study.protocol()
    if (
        CFG["model"] != ARM
        or CFG["streaming"]["anchor"] != ANCHOR
        or tuple(CFG["verification"]["corpora"]) != study.bank.DOMAINS
        or CFG["deadline_ms"] != 80
        or CFG["streaming"]["samples"] != SAMPLES
        or CFG["verification"]["threads"] != torch.get_num_threads()
    ):
        raise ValueError("Different replay configuration")
    return {
        "plan": sha(PLAN),
        "fusion": sha(Path("src/adaptive_s2s/fused_listener.py")),
        "runtime": sha(Path("scripts/v6_chunk_runtime.py")),
        "benchmark": sha(Path("scripts/v6_fused_listener.py")),
        "encoder": sha(study.job.FIT),
        "anchor": study.src.extraction(ANCHOR)["checkpoint"],
        "fit": sha(study.bank.FIT),
        "predictions": sha(study.bank.PRED),
        "torch": str(torch.__version__),
    }


def run():
    sources = validate()
    frozen = committed(study.bank.PRED)
    fit_info = committed(study.bank.FIT)
    parts = study.src.prior.panel(False)
    if frozen["new_fit"] != sources["fit"] or frozen["trajectory"] != study.src.prior.identity(
        parts
    ):
        raise ValueError("Different reference speakers")
    session = ListenerSession(build(), relative_heads(fit_info))
    groups = {}
    all_traces = []
    results = []
    for domain in study.bank.DOMAINS:
        data = evaluate(
            session,
            domain,
            parts[domain]["actors"],
            frozen["arrays"][ARM][domain],
            fit_info["device"],
        )
        results.append(data[:4])
        all_traces.extend(data[-1])
        groups[domain] = summarize(*data)
        print(domain, groups[domain]["ticks"], groups[domain]["time"]["p95"], flush=True)
    merged = [np.concatenate(group) for group in zip(*results, strict=True)]
    groups["all"] = summarize(*merged, all_traces)
    if validate() != sources:
        raise ValueError("Changed during replay")
    return {"inputs": sources, "corpora": groups}


def main(verify):
    if not verify and OUT.exists():
        raise ValueError("Frozen observation exists")
    previous = committed(OUT) if verify else None
    result = run()
    if verify:
        check_replay(previous, result)
    else:
        write_once(OUT, result)
    data = result["corpora"]["all"]
    print(
        digest(OUT),
        data["pass"],
        data["top1"],
        data["comparisons"],
        data["score_max_error"],
        data["time"]["p95"],
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--verify", action="store_true")
    torch.set_num_threads(1)
    main(cli.parse_args().verify)
