import json
import time
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import action_transfer_contour as c
import action_transfer_draft as draft
import action_transfer_readout as ro
import action_transfer_support as support
import numpy as np
from action_transfer_icsi import digest
from action_transfer_stage import CACHE, PLAN, atomic, fold, identifier, read_manifest
from action_transfer_stream import HISTORY, Gate

REGISTERED = PLAN.with_name("action_transfer_replay.json")
SPEC = json.loads(REGISTERED.read_text())
MODES = tuple(SPEC["cost_arms"])
TRACE_FRAMES = HISTORY + draft.QUIET
RESULT = CACHE / "support" / "replay.json"


@dataclass(frozen=True, slots=True)
class Trigger:
    cut_ms: int
    timing: np.ndarray
    strength: np.ndarray
    history: bytes


class TriggerStream:
    def __init__(self):
        self.gate = Gate()
        self.levels = deque(maxlen=TRACE_FRAMES)
        self.total = self.peak = self.active_total = self.active_peak = 0

    def feed(self, level):
        if not isinstance(level, (int, np.integer)) or not 0 <= level <= 200:
            raise ValueError("Quantized level must be in [0, 200]")
        level = int(level)
        self.levels.append(level)
        burst = self.gate.feed(level)
        active = self.gate.binary[-1]
        if active and self.gate.voiced == 1:
            self.total = self.peak = 0
        if self.gate.voiced:
            self.total += level
            self.peak = max(level, self.peak)
        if active:
            self.active_total = self.total
            self.active_peak = self.peak
        if not burst:
            return None
        width = burst // draft.FRAME_MS
        timing = np.asarray(draft.timing(self.gate, burst), dtype=np.float32)
        strength = np.asarray(
            [timing[0], self.active_total / width / 200, self.active_peak / 200], dtype=np.float32
        )
        return Trigger(self.gate.frame * draft.FRAME_MS, timing, strength, bytes(self.levels))


@dataclass(frozen=True, slots=True)
class Draft:
    launch: bool
    score: float | None
    support_score: float | None


@dataclass(frozen=True, slots=True)
class Policy:
    name: str
    base: c.Linear
    threshold: float | None
    heads: dict
    floors: dict

    @classmethod
    def load(cls):
        record, heads = support.load(SPEC["support_train_sha256"])
        base, models = c.read_selection(support.SPEC["training_lock"])
        name = base["selected"]
        if name != "unit_edge" or name != support.SPEC["base"]:
            raise ValueError("Unexpected base architecture")
        return cls(
            name,
            models[name],
            base["results"][name]["cut"],
            heads,
            {k: v["floor"] for k, v in record["results"].items()},
        )

    def decide(self, event, raw_window, unit_pool, mode="acoustic_first"):
        if mode not in MODES:
            raise ValueError("Unknown replay order")
        arm, _, order = mode.rpartition("_")
        data = {"clock": event.timing[None, :], "strength": event.strength[None, :]}
        support_score = None
        if mode == "duration_strength_first":
            support_score = self.support_score(arm, data)
            if support_score < self.floors[arm]:
                return Draft(False, None, support_score)
        frames = np.asarray(raw_window(), dtype=np.float32)
        if frames.shape != (c.T, 42):
            raise ValueError("Expected one causal feature window")
        frames = frames[None, :, :]
        trace = np.frombuffer(event.history, dtype=np.uint8)
        keys = np.array([[0, len(trace) * draft.FRAME_MS]])
        data.update(
            raw=draft.pool(frames, 4),
            rhythm=c.rhythm(trace[None, :], keys, data["clock"]),
            edge=c.edge(frames, data["clock"]),
        )
        if mode == "acoustic_first":
            support_score = self.support_score(arm, data)
            if support_score < self.floors[arm]:
                return Draft(False, None, support_score)
        unit = np.asarray(unit_pool(), dtype=np.float32)
        if unit.ndim != 1 or not np.isfinite(unit).all():
            raise ValueError("Malformed unit232 pool")
        data["unit"] = unit[None, :]
        score = float(self.base.scores([data[k] for k in c.ARCH[self.name]["blocks"]])[0])
        if not np.isfinite(score):
            raise ValueError("Non-finite action score")
        accepted = self.threshold is not None and score >= self.threshold
        if order == "eager" or (order == "post" and accepted):
            support_score = self.support_score(arm, data)
        supported = support_score is None or support_score >= self.floors[arm]
        return Draft(supported and accepted, score, support_score)

    def support_score(self, name, data):
        value = float(self.heads[name].scores([data[k] for k in support.MODELS[name]])[0])
        if not np.isfinite(value):
            raise ValueError("Non-finite support score")
        return value


class Request:
    __slots__ = ("array", "asked", "index")

    def __init__(self, array, index):
        self.array = array
        self.index = index
        self.asked = False

    def __call__(self):
        if self.asked:
            raise ValueError("Duplicate feature request")
        self.asked = True
        return self.array[self.index]


def frozen_proxy():
    report = PLAN.with_name("action_transfer_draft_dev.json")
    if digest(report) != SPEC["stage_one_sha256"]:
        raise ValueError("Historical inference accounting changed")
    original = json.loads(report.read_text())
    cost = original["train"]["arms"]["unit232"]
    cached = original["smoke"]["arms"]["unit232"]["events"]
    cfg = SPEC["frozen_cost_scenarios"]
    if (cost["elapsed_s"], cost["load_s"], cost["events"], cached) != (
        cfg["seconds"],
        cfg["load_seconds"],
        cfg["total_training_events"],
        cfg["cached_training_events"],
    ):
        raise ValueError("Historical measurements changed")
    proxy = 1e6 * (cost["elapsed_s"] - cost["load_s"]) / (cfg["views"] * (cost["events"] - cached))
    if (
        abs(proxy - cfg["trigger_only_encoder_proxy_us"]) > 1e-6
        or cfg["shared_continuous_encoder_incremental_us"] != 0
    ):
        raise ValueError("Unexpected cost projection")
    return proxy


def expected_predictions():
    if digest(support.RESULT) != SPEC["support_dev_sha256"]:
        raise ValueError("Recalibrated support decisions")
    if digest(PLAN.with_name("action_transfer_support_dev.json")) != SPEC["support_report_sha256"]:
        raise ValueError("Development ledger changed")
    record = json.loads(support.RESULT.read_text())
    if record["lock_sha256"] != SPEC["support_train_sha256"]:
        raise ValueError("Support lock mismatch")
    saved = support.FOLDER / "dev_scores.npz"
    if digest(saved) != record["scores_sha256"]:
        raise ValueError("Changed expectations")
    with np.load(saved, allow_pickle=False) as z:
        if z["signature"].item() != record["all_gate_digest"]:
            raise ValueError("Wrong decision identity")
        values = {k: z[k] for k in ("base", *support.MODELS)}
    if any(x.shape != (SPEC["decisions"],) or not np.isfinite(x).all() for x in values.values()):
        raise ValueError("Malformed score ledger")
    return record, values


def clip(row):
    if fold(row["clip"]) != "dev":
        raise ValueError("Only cached development triggers")
    path = draft.cache_path(row, "raw")
    with np.load(path, allow_pickle=False) as raw:
        if raw["signature"].item() != draft.stamp(row, "raw"):
            raise ValueError("Wrong acoustic features")
        keys = raw["ids"]
        clock = raw["timing"]
        trace = raw["trace"]
        frames = raw["frames"]
    with np.load(draft.cache_path(row, "unit232"), allow_pickle=False) as z:
        if z["signature"].item() != draft.stamp(row, "unit232", digest(path)) or not np.array_equal(
            keys, z["ids"]
        ):
            raise ValueError("Unmatched unit232 decisions")
        unit = z["ordered"]
    if len(keys) != len(unit) or len(keys) != len(frames):
        raise ValueError("Changed replay length")
    return keys, clock, trace, frames, unit


def stream_events(trace):
    for channel, samples in enumerate(trace):
        stream = TriggerStream()
        for level in samples:
            event = stream.feed(level)
            if event is not None:
                yield channel, event


def order(index, replicate):
    start = index % len(MODES)
    modes = MODES[start:] + MODES[:start]
    return modes if replicate == 0 else modes[::-1]


def check(policy, mode, answer, raw_asked, unit_asked, reference, i):
    arm, _, sequence = mode.rpartition("_")
    base = reference["base"][i]
    accepted = policy.threshold is not None and base >= policy.threshold
    support_value = None if mode == "base" or (sequence == "post" and not accepted) else reference[arm][i]
    supported = support_value is None or support_value >= policy.floors[arm]
    needed = sequence != "first" or supported
    raw_needed = mode != "duration_strength_first" or supported
    if answer.launch != (accepted and supported) or raw_asked != raw_needed or unit_asked != needed:
        raise ValueError(f"Incorrect decision or callback count in {mode}")
    if (answer.score is not None) != needed or (answer.support_score is None) != (support_value is None):
        raise ValueError("Wrong deferred result")
    e = abs(answer.score - base) if needed else 0.0
    s = abs(answer.support_score - support_value) if support_value is not None else 0.0
    if max(e, s) > 1e-5:
        raise ValueError("Single-event and batch scores diverged")
    return max(e, s)


def intervals(roots):
    subsets = ro.groups(np.asarray(roots))
    k = len(subsets)
    weights = np.random.default_rng(SPEC["timing"]["seed"]).multinomial(
        k, np.full(k, 1 / k), size=SPEC["timing"]["resample_source_roots"]
    )
    totals = weights @ np.array([len(ix) for ix in subsets])

    def summarize(values):
        draws = weights @ np.array([values[ix].sum() for ix in subsets])
        return {"mean": float(values.mean()), "paired_95": ro.interval(draws / totals)}

    return summarize


def compare(eager, first, timing, unit, ci, proxy):
    saved = timing[eager].mean(1) - timing[first].mean(1)
    skipped = unit[eager].astype(int) - unit[first].astype(int)
    if np.any(skipped < 0):
        raise ValueError("Deferral added requests")
    return {
        "skipped_requests": int(skipped.sum()),
        "skipped_fraction": ci(skipped),
        "policy_saved_us": ci(saved),
        "policy_saved_us_by_pass": (timing[eager] - timing[first]).mean(0).tolist(),
        "policy_saved_seconds_per_pass": float(saved.sum() / 1e6),
        "shared_stream_encoder_saved_us": 0.0,
        "trigger_only_projected_total_saved_us": ci(saved + proxy * skipped),
        "break_even_incremental_unit_cost_us": ro.ratio(max(0.0, -saved.sum()), skipped.sum()),
    }


def summarize(timing, raw, unit, actions):
    by_request = {}
    for condition, selected in (("requested", unit), ("skipped", ~unit)):
        if selected.any():
            by_request[condition] = {
                "n": int(selected.sum()),
                "p50_us": float(np.median(timing[selected])),
                "p95_us": float(np.quantile(timing[selected], 0.95)),
            }
    return {
        "calls": int(timing.size),
        "mean_us": float(timing.mean()),
        "p50_us": float(np.median(timing)),
        "p95_us": float(np.quantile(timing, 0.95)),
        "p99_us": float(np.quantile(timing, 0.99)),
        "pass_means_us": timing.mean(0).tolist(),
        "raw_requests": int(raw.sum()),
        "unit_requests": int(unit.sum()),
        "launched": int(actions.sum()),
        "decision_digest": identifier(actions.tolist()),
        "unit_request_subsets": by_request,
    }


def run():
    begin = time.monotonic()
    policy = Policy.load()
    proxy = frozen_proxy()
    record, reference = expected_predictions()
    rows = read_manifest()["dev"]
    n = SPEC["decisions"]
    if len(rows) != SPEC["clips"] or SPEC["passes"] != 2:
        raise ValueError("Unregistered replay design")
    times = {k: np.zeros((n, 2), float) for k in MODES}
    raw = {k: np.zeros(n, bool) for k in MODES}
    unit = {k: np.zeros(n, bool) for k in MODES}
    launches = {k: np.zeros(n, bool) for k in MODES}
    identities = []
    roots = []
    stream_ns = total_frames = 0
    drift = 0.0
    i = 0
    for row in rows:
        keys, clock, trace, frames, pools = clip(row)
        events = stream_events(trace)
        total_frames += trace.size
        idx = 0
        while True:
            tick = time.perf_counter_ns()
            entry = next(events, None)
            stream_ns += time.perf_counter_ns() - tick
            if entry is None:
                break
            ch, event = entry
            if idx >= len(keys) or i >= n:
                raise ValueError("Extra trigger")
            if (ch, event.cut_ms) != tuple(keys[idx]) or not np.array_equal(clock[idx], event.timing):
                raise ValueError("Trigger changed on causal replay")
            identities.append([row["audio"], ch, event.cut_ms])
            roots.append(row["source"])
            if i < SPEC["untimed_warmup_events"]:
                for mode in MODES:
                    policy.decide(event, Request(frames, idx), Request(pools, idx), mode)
            for rep in range(SPEC["passes"]):
                for mode in order(i, rep):
                    raw_fetch, unit_fetch = Request(frames, idx), Request(pools, idx)
                    tick = time.perf_counter_ns()
                    answer = policy.decide(event, raw_fetch, unit_fetch, mode)
                    times[mode][i, rep] = (time.perf_counter_ns() - tick) / 1000
                    drift = max(
                        drift, check(policy, mode, answer, raw_fetch.asked, unit_fetch.asked, reference, i)
                    )
                    raw[mode][i] = raw_fetch.asked
                    unit[mode][i] = unit_fetch.asked
                    launches[mode][i] = answer.launch
            i += 1
            idx += 1
        if idx != len(keys):
            raise ValueError("Missing trigger")
    if i != n or identifier(identities) != record["all_gate_digest"]:
        raise ValueError("Changed decision stream")
    ci = intervals(roots)
    pairs = {}
    post = {}
    for earlier, later in SPEC["same_policy_pairs"]:
        after = later.removesuffix("_first") + "_post"
        if not np.array_equal(launches[earlier], launches[later]) or not np.array_equal(
            launches[after], launches[later]
        ):
            raise ValueError("Changed speculative policy")
        pairs[later] = compare(earlier, later, times, unit, ci, proxy)
        post[later] = compare(after, later, times, unit, ci, proxy)
        if launches[later].sum() != record["tables"][later.rpartition("_")[0]]["launched"]:
            raise ValueError("Changed action totals")
    if launches["base"].sum() != record["tables"]["original"]["launched"]:
        raise ValueError("Changed base total")
    pointwise = support.FOLDER / "replay.npz"
    draft.save(pointwise, record["all_gate_digest"], **times)
    report = {
        "ended_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "elapsed_s": time.monotonic() - begin,
        "implementation_sha256": digest(Path(__file__)),
        "protocol_sha256": digest(REGISTERED),
        "timing_sha256": digest(pointwise),
        "clips": len(rows),
        "source_roots": len(set(roots)),
        "gates": i,
        "gate_digest": identifier(identities),
        "trace_frames": total_frames,
        "trace_seconds": stream_ns / 1e9,
        "max_score_error": float(drift),
        "proxy_us": proxy,
        "new_encoder_runs": 0,
        "timings": {k: summarize(times[k], raw[k], unit[k], launches[k]) for k in MODES},
        "paired": pairs,
        "paired_against_post": post,
        "raw_windows_cached": True,
        "unit_pools_cached": True,
    }
    atomic(RESULT, report)
    print(json.dumps({"paired": pairs, "checked": i, "digest": digest(RESULT)}, sort_keys=True), flush=True)


if __name__ == "__main__":
    run()
