import argparse
import hashlib
import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import action_transfer_draft as draft
import action_transfer_readout as ro
import numpy as np
from action_transfer_icsi import digest
from action_transfer_stage import CACHE, PLAN, atomic, identifier
from action_transfer_stream import HISTORY, OFF, ON

PROTOCOL = PLAN.with_name("action_transfer_contour.json")
CONFIG = json.loads(PROTOCOL.read_text())
ARCH = CONFIG["controls"] | CONFIG["candidates"]
OUT = CACHE / "contour"
LOCK = OUT / "train.json"
HOLD = OUT / "development.json"
T = draft.TICKS * 4
LIMIT = CONFIG["selection"]["limit"]


def fingerprints():
    files = {"base_plan": PLAN, "extractor": Path(draft.__file__), "readout": Path(ro.__file__)}
    ids = {k: digest(v) for k, v in files.items()}
    if any(ids[k] != CONFIG[k + "_sha256"] for k in ids):
        raise ValueError("Frozen inputs changed")
    return ids | {"protocol": digest(PROTOCOL), "code": digest(Path(__file__))}


def burst_ms(clock):
    if not np.isfinite(clock).all() or clock.ndim != 2 or clock.shape[1] != 16:
        raise ValueError("Invalid timing data")
    duration = np.rint(np.expm1(clock[:, 0].astype(np.float64))).astype(np.int64)
    if np.any(duration < 4 * draft.FRAME_MS) or np.any(duration % draft.FRAME_MS):
        raise ValueError("Non-integral trigger duration")
    return duration


def rhythm(trace, ids, clock):
    if len(ids) != len(clock):
        raise ValueError("Bad timing keys")
    spans = burst_ms(clock) // draft.FRAME_MS
    offsets = ids[:, 1] // draft.FRAME_MS - draft.QUIET
    if (
        np.any(offsets < np.minimum(spans, HISTORY))
        or np.any(offsets > trace.shape[1])
        or np.any(ids[:, 1] % draft.FRAME_MS)
        or np.any(ids[:, 0] < 0)
        or np.any(ids[:, 0] >= trace.shape[0])
    ):
        raise ValueError("Timing outside cached trace")
    result = []
    for channel, end, width in zip(ids[:, 0], offsets, spans, strict=True):
        start = end - width
        burst = trace[channel, max(start, end - HISTORY) : end]
        previous = trace[channel, max(0, start - HISTORY) : start] if width < HISTORY else []
        profile = np.zeros(HISTORY, np.float32)
        if len(previous):
            available = min(len(previous), HISTORY - width)
            profile[-available:] = np.asarray(previous[-available:]) / 200
        active = burst >= ON
        strong = profile >= ON / 200
        gap = HISTORY - 1 - np.flatnonzero(strong)[-1] if strong.any() else HISTORY
        split = np.count_nonzero(active[1:] & ~active[:-1])
        silence = np.count_nonzero(~active)
        tail = burst[::-1] < OFF
        last = int(np.argmax(tail)) if tail.any() else len(tail)
        features = [
            np.log1p(gap),
            np.log1p(last),
            np.log1p(split),
            np.log1p(silence),
            active.mean(),
            burst.std() / 200,
            np.log1p(width) / (split + 1),
        ]
        features.extend(min(1, width / i) for i in (8, 16, 32, 64))
        for i in (8, 16, 32, 64, HISTORY):
            features.extend([profile[-i:].mean(), strong[-i:].mean()])
        result.append(features)
    return np.asarray(result, dtype=np.float32).reshape(-1, 21)


def mean_pool(values, mask):
    total = mask.sum(1)
    return (values * mask).sum(1) / np.maximum(total, 1)


def slope(values, mask):
    x = np.arange(1 - T, 1, dtype=np.float32)[None, :, None] / 5
    avg = mean_pool(x, mask)
    centered = (x - avg[:, None]) * mask
    n = (centered * values).sum(1)
    d = (centered**2).sum(1)
    return np.divide(n, d, out=np.zeros_like(n), where=d > 0.001)


def edge(frames, clock):
    if frames.shape != (len(clock), T, 42) or not np.isfinite(frames).all():
        raise ValueError("Bad terminal input")
    n = np.minimum(T, np.rint(burst_ms(clock) / 20.0).astype(int))[:, None]
    lag = np.arange(T - 1, -1, -1)[None, :]
    valid = lag < n
    voiced = frames[:, :, 36] > 0
    bands = frames[:, :, :32].reshape(len(clock), T, 4, 8).mean(-1)
    bands -= bands.mean(-1, keepdims=True)
    features = np.concatenate((frames[:, :, 32:], bands), axis=2)
    mask = np.broadcast_to(valid[:, :, None], features.shape).copy()
    mask[:, :, 1:4] &= voiced[:, :, None]

    def segment(selection):
        return mean_pool(features, mask & selection[:, :, None])

    onset = segment(lag >= n - 10)
    finish = segment(lag < 10)
    global_mean = segment(valid)
    near = segment(lag < 4)
    middle = segment((lag < 20) & (lag >= np.minimum(10, n // 2)))
    inside = segment((lag < 8) & (lag >= 4))
    values = [global_mean, finish - onset, finish - middle, near - inside, finish - global_mean]
    for window in (10, 15):
        chosen = mask & (lag < window)[:, :, None]
        trend = slope(features, chosen)
        values.extend((trend, np.abs(trend[:, [0, 1, 2, 6]])))
    relevant = voiced & valid
    last = np.where(relevant, lag, T).min(1)
    valid_pitch = relevant & (lag < 15)
    peak = np.where(valid_pitch, features[:, :, 1], -100).max(1)
    low = np.where(valid_pitch, features[:, :, 1], 100).min(1)
    transitions = np.count_nonzero((~relevant[:, :-1]) & relevant[:, 1:], axis=1)
    frame_count = relevant.sum(1)
    values.append(
        np.column_stack(
            [
                np.log1p(last),
                valid_pitch.any(1),
                np.maximum(peak - low, 0),
                frame_count / np.maximum(n[:, 0], 1),
                np.log1p(transitions),
                np.log1p(frame_count / (transitions + 1)),
            ]
        )
    )
    return np.concatenate(values, axis=1).astype(np.float32)


def blocks(collection, shuffled):
    view = "shuffled" if shuffled else "ordered"
    raw = collection.features("raw", view)[1]
    unit = collection.features("unit232", view)[1]
    rhythms = []
    edges = []
    for row, idx, keys in zip(collection.rows, collection.selections, collection.clip_ids, strict=True):
        if not len(idx):
            continue
        with np.load(draft.cache_path(row, "raw"), allow_pickle=False) as z:
            ids = keys[idx]
            clock = z["timing"][idx]
            frames = z["frames"][idx]
            if shuffled:
                frames = draft.shuffle(frames, ids, row["audio"])
            rhythms.append(rhythm(z["trace"], ids, clock))
            edges.append(edge(frames, clock))
    result = {
        "clock": collection.clock,
        "raw": raw,
        "unit": unit,
        "rhythm": np.concatenate(rhythms),
        "edge": np.concatenate(edges),
    }
    if any(len(v) != len(collection.safe) or not np.isfinite(v).all() for v in result.values()):
        raise ValueError("Inconsistent features")
    return result


def split(source):
    count = CONFIG["selection"]["folds"]
    order = sorted(set(source), key=lambda s: hashlib.sha256(("draft-contour-v1:" + s).encode()).hexdigest())
    if len(order) < count:
        raise ValueError("Too few source sessions")
    allocation = {key: i % count for i, key in enumerate(order)}
    return np.array([allocation[key] for key in source])


def design(name, data, idx):
    return [data[field][idx] for field in ARCH[name]["blocks"]]


def heads(name, safe, complete):
    if np.any(safe & ~complete):
        raise ValueError("Safe decisions must be human-complete")
    if ARCH[name]["model"] == "direct":
        return [(np.ones(len(safe), bool), safe)]
    return [(np.ones(len(safe), bool), complete), (complete, safe[complete])]


@dataclass(frozen=True)
class Linear:
    weight: np.ndarray
    bias: np.ndarray
    iterations: np.ndarray

    def scores(self, x):
        if sum(a.shape[1] for a in x) != self.weight.shape[1]:
            raise ValueError("Wrong feature width")
        z = self.bias[None, :] + np.concatenate(x, axis=1).astype(np.float64) @ self.weight.T
        if z.shape[1] == 1:
            return z[:, 0]
        if z.shape[1] != 2:
            raise ValueError("Expected one direct head or two conditional heads")
        return -np.logaddexp(0.0, -z).sum(axis=1)

    def arrays(self):
        return {"weight": self.weight, "bias": self.bias, "iterations": self.iterations}


@dataclass(frozen=True)
class DraftReplay:
    name: str
    model: Linear
    threshold: float | None

    @classmethod
    def load(cls, expected):
        record, models = read_selection(expected)
        key = record["selected"]
        return cls(key, models[key], record["results"][key]["cut"])

    def decide(self, *, frames, timing, levels, unit_pool=None):
        if np.shape(frames) != (T, 42) or np.shape(timing) != (16,):
            raise ValueError("Expected one causal decision")
        x = np.asarray(frames, dtype=np.float32)[None, :, :]
        clock = np.asarray(timing, dtype=np.float32)[None, :]
        trace = (
            np.frombuffer(levels, dtype=np.uint8)
            if isinstance(levels, (bytes, bytearray))
            else np.asarray(levels)
        )
        if (
            trace.ndim != 1
            or len(trace) <= draft.QUIET
            or not np.isfinite(trace).all()
            or np.min(trace) < 0
            or np.max(trace) > 200
        ):
            raise ValueError("Invalid gate history")
        trace = trace[-(HISTORY + draft.QUIET) :].astype(np.uint8)
        if trace[-draft.QUIET - 1] < OFF or trace[-draft.QUIET] >= OFF or np.any(trace[-draft.QUIET :] >= ON):
            raise ValueError("History does not end at an observed pause")
        values = {"clock": clock, "raw": draft.pool(x, 4)}
        fields = ARCH[self.name]["blocks"]
        if "rhythm" in fields:
            values["rhythm"] = rhythm(trace[None, :], np.array([[0, len(trace) * draft.FRAME_MS]]), clock)
        if "edge" in fields:
            values["edge"] = edge(x, clock)
        if "unit" in fields:
            if unit_pool is None or np.ndim(unit_pool) != 1 or not np.isfinite(unit_pool).all():
                raise ValueError("A frozen unit232 tick pool is required")
            values["unit"] = np.asarray(unit_pool, dtype=np.float32)[None, :]
        score = float(self.model.scores([values[k] for k in fields])[0])
        if not np.isfinite(score):
            raise ValueError("Non-finite score")
        return score, self.threshold is not None and score >= self.threshold


def benchmark(name, collection, values, result):
    path = OUT / (name + ".npz")
    if digest(path) != result["sha256"]:
        raise ValueError("Fitted head changed")
    with np.load(path, allow_pickle=False) as z:
        head = Linear(z["weight"], z["bias"], z["iterations"])
    replay = DraftReplay(name, head, result["cut"])
    scores = head.scores(design(name, values, np.arange(len(collection.safe))))
    times = []
    errors = []
    pos = 0
    for row, selected, keys in zip(collection.rows, collection.selections, collection.clip_ids, strict=True):
        if not len(selected):
            continue
        with np.load(draft.cache_path(row, "raw"), allow_pickle=False) as inputs:
            trace = inputs["trace"]
            windows = inputs["frames"]
            for i, index in enumerate(selected[:2]):
                track, cut = keys[index]
                end = cut // draft.FRAME_MS
                levels = trace[track, max(0, end - HISTORY - draft.QUIET) : end]
                frames = windows[index]
                timing = values["clock"][pos + i]
                unit = values["unit"][pos + i]
                tick = time.perf_counter_ns()
                score, issued = replay.decide(frames=frames, timing=timing, levels=levels, unit_pool=unit)
                times.append((time.perf_counter_ns() - tick) / 1000)
                actual = scores[pos + i]
                errors.append(abs(score - actual))
                if not np.isclose(score, actual, atol=1e-5, rtol=1e-5) or issued != (
                    result["cut"] is not None and actual >= result["cut"]
                ):
                    raise ValueError("Single-decision and batch replay disagree")
        pos += len(selected)
    if pos != len(collection.safe) or not times:
        raise ValueError("Empty or misaligned replay")
    return {
        "calls": len(times),
        "p50_us": float(np.median(times)),
        "p95_us": float(np.quantile(times, 0.95)),
        "max_abs_difference": float(max(errors)),
        "parameter_bytes": int(head.weight.nbytes + head.bias.nbytes),
        "cached_20ms_inputs": True,
        "cached_unit232_pool": "unit" in ARCH[name]["blocks"],
    }


def train(name, data, safe, complete, idx):
    tasks = heads(name, safe[idx], complete[idx])
    weights = []
    offsets = []
    iters = []
    for keep, target in tasks:
        if not 0 < target.sum() < len(target):
            raise ValueError("One-class training fold")
        norms, weight, offset, niter = ro.fit_head(design(name, data, idx[keep]), target)
        scaled = weight / norms.scale
        if len(tasks) == 2:
            offset += np.log(target.sum() / (~target).sum())
        weights.append(scaled)
        offsets.append(offset - norms.center @ scaled)
        iters.append(niter)
    return Linear(np.stack(weights), np.asarray(offsets), np.asarray(iters))


def objective(safe, scores):
    if not np.isfinite(scores).all():
        raise ValueError("Invalid cross-validation score")
    coverage = []
    for i in range(1, 11):
        cut = ro.threshold(safe, scores, i / 100)
        starts = ro.launch(scores, cut)
        coverage.append(float(starts[safe].mean()))
    final = ro.threshold(safe, scores, LIMIT)
    return {
        "mean_coverage": float(np.mean(coverage)),
        "coverage_grid": coverage,
        "cut": final,
        "coverage": coverage[-1],
        "fpr": float(ro.launch(scores, final)[~safe].mean()),
        "auc": ro.auc(safe, scores),
    }


def select_name(rows):
    names = CONFIG["candidates"]
    return max(names, key=lambda name: (rows[name]["mean_coverage"], rows[name]["coverage"]))


def fit_and_lock(name, collection, data, fold, mode):
    before = time.monotonic()
    safe = collection.safe
    complete = collection.act == "complete"
    predicted = np.full(len(safe), np.nan)
    for group in np.unique(fold):
        inside = np.flatnonzero(fold != group)
        outside = np.flatnonzero(fold == group)
        if set(collection.source[inside]) & set(collection.source[outside]):
            raise ValueError("Source overlap")
        model = train(name, data, safe, complete, inside)
        predicted[outside] = model.scores(design(name, data, outside))
    scores = objective(safe, predicted)
    refit = train(name, data, safe, complete, np.arange(len(safe)))
    slug = name + mode
    path = OUT / (slug + ".npz")
    draft.save(
        path,
        identifier({"inputs": fingerprints(), "head": slug, "data": collection.report["decision_digest"]}),
        out_of_fold=predicted,
        **refit.arrays(),
    )
    scores.update(
        sha256=digest(path),
        width=int(refit.weight.shape[1]),
        iterations=refit.iterations.tolist(),
        seconds=round(time.monotonic() - before, 4),
    )
    print(slug, *(round(scores[k], 5) for k in ("mean_coverage", "coverage", "fpr", "auc")), flush=True)
    return scores


def select():
    from sklearn import __version__ as version

    if LOCK.exists():
        raise ValueError("Training scores already locked")
    started = time.monotonic()
    frozen = fingerprints()
    collection = ro.decisions("train")
    fold = split(collection.source)
    data = blocks(collection, False)
    results = {name: fit_and_lock(name, collection, data, fold, "") for name in ARCH}
    best = select_name(results)
    timings = {k: benchmark(k, collection, data, results[k]) for k in ("raw", best)}
    del data
    shuffled = blocks(collection, True)
    results[best + "_shuffled"] = fit_and_lock(best, collection, shuffled, fold, "_shuffled")
    partitions = [
        {
            "fold": int(v),
            "source_count": len(set(collection.source[fold == v])),
            "n": int((fold == v).sum()),
            "safe": int(collection.safe[fold == v].sum()),
        }
        for v in np.unique(fold)
    ]
    if frozen != fingerprints():
        raise ValueError("Source changed during training")
    atomic(
        LOCK,
        {
            "ended_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "inputs": frozen,
            "data": collection.report,
            "selected": best,
            "replay": timings,
            "folds": partitions,
            "fold_sha256": identifier(fold.tolist()),
            "results": results,
            "sklearn": version,
            "numpy": np.__version__,
            "seconds": round(time.monotonic() - started, 4),
        },
    )
    print("locked", best, digest(LOCK), flush=True)


def read_selection(expected):
    if not expected or digest(LOCK) != expected:
        raise ValueError("Unverified training lock")
    choices = json.loads(LOCK.read_text())
    if choices["inputs"] != fingerprints() or select_name(choices["results"]) != choices["selected"]:
        raise ValueError("Changed protocol")
    models = {}
    for slug, row in choices["results"].items():
        path = OUT / (slug + ".npz")
        if digest(path) != row["sha256"]:
            raise ValueError("Changed weights")
        with np.load(path, allow_pickle=False) as z:
            models[slug] = Linear(z["weight"], z["bias"], z["iterations"])
    return choices, models


def report_scores(collection, predicted, cuts, draws):
    metrics = {}
    bootstrap = {}
    for name, values in predicted.items():
        started = ro.launch(values, cuts[name])
        result = ro.metrics(collection.safe, collection.act, collection.reentry, values, started)
        sample = ro.resample(collection.safe, values, started, draws)
        result.update(cut=cuts[name], intervals={k: ro.interval(v) for k, v in sample.items()})
        metrics[name] = result
        bootstrap[name] = sample
    return metrics, bootstrap


def compare(collection, selected, predicted, cuts, draws):
    metrics, boot = report_scores(collection, predicted, cuts, draws)
    names = ["raw", "rhythm", selected + "_shuffled", selected + "_permuted_eval"]
    return {
        "metrics": metrics,
        "paired": {name: ro.paired_compare(metrics, boot, selected, name) for name in names},
    }


def validate(expected):
    started = time.monotonic()
    choices, models = read_selection(expected)
    selected = choices["selected"]
    collection = ro.decisions("dev")
    ix = np.arange(len(collection.safe))
    data = blocks(collection, False)
    values = {name: models[name].scores(design(name, data, ix)) for name in ARCH}
    del data
    other = blocks(collection, True)
    values[selected + "_shuffled"] = models[selected + "_shuffled"].scores(design(selected, other, ix))
    values[selected + "_permuted_eval"] = models[selected].scores(design(selected, other, ix))
    baseline = ro.HEADS / "development.npz"
    reference = PLAN.with_name("action_transfer_draft_dev.json")
    if digest(reference) != CONFIG["prior_development_report_sha256"]:
        raise ValueError("Changed development reference")
    previous = json.loads(reference.read_text())["development"]
    if digest(baseline) != previous["dev_scores_sha256"]:
        raise ValueError("Changed development predictions")
    for field in ("label_digest", "decision_digest"):
        if (
            collection.report[field] != previous["dev"][field]
            or choices["data"][field] != previous["train"][field]
        ):
            raise ValueError("Changed decision population")
    with np.load(baseline, allow_pickle=False) as prior:
        if prior["signature"].item() != collection.report["decision_digest"]:
            raise ValueError("Development keys changed")
        if not np.allclose(prior["raw"], values["raw"], rtol=1e-7, atol=1e-8):
            raise ValueError("Failed to reproduce the raw baseline")
    frozen = {k: r["cut"] for k, r in choices["results"].items()}
    frozen[selected + "_permuted_eval"] = frozen[selected]
    calibrated = {k: ro.threshold(collection.safe, v, LIMIT) for k, v in values.items()}
    calibrated[selected + "_permuted_eval"] = calibrated[selected]
    draws = ro.paired_draws(collection.safe, collection.source)
    strict = compare(collection, selected, values, frozen, draws)
    matched = compare(collection, selected, values, calibrated, draws)
    evidence = matched["paired"]["raw"]["coverage"]
    score_path = OUT / "development.npz"
    draft.save(score_path, collection.report["decision_digest"], **values)
    record = {
        "selected": selected,
        "lock_sha256": expected,
        "scores_sha256": digest(score_path),
        "data": collection.report,
        "frozen": strict,
        "matched": matched,
        "matched_coverage_gain_at_cap": evidence["paired_95"][0] > 0
        and strict["metrics"][selected]["fpr"] <= LIMIT
        and evidence["delta"] > 0,
        "seconds": round(time.monotonic() - started, 4),
        "ended_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    atomic(HOLD, record)
    print("validated", selected, digest(HOLD), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    command = parser.add_subparsers(dest="step", required=True)
    command.add_parser("select")
    evaluate = command.add_parser("validate")
    evaluate.add_argument("--lock", required=True)
    opts = parser.parse_args()
    if opts.step == "select":
        select()
    else:
        validate(opts.lock)
