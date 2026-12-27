import hashlib
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from enum import Enum
from itertools import groupby
from zipfile import ZipFile

import numpy as np
from reasoning_gap_data import (
    CLOCK,
    EXPERIMENT,
    HORIZON,
    ROOT,
    annotation_archive,
    digest,
    manifest,
    require,
    validate_manifest,
    write_json,
)
from reasoning_gap_external_data import committed
from reasoning_gap_external_store import check_scripts
from reasoning_gap_reference import HANDOVER, reference
from reasoning_gap_score import delta
from reasoning_gap_smart_ami import (
    CACHE,
    LOCK,
    RESULT,
    provenance,
    receipts,
    restore,
    sources,
)
from reasoning_gap_smart_ami_score import NS, ledger
from reasoning_gap_smart_live import FALLBACK, TIMEOUT, SmartRule
from reasoning_gap_study import frozen_output, frozen_rows
from reasoning_gap_trigger import FIRST, track

from inkling_duplex.turns import TurnSettings, TurnTaker

FRAME = CLOCK / 1e6
PLAN = EXPERIMENT / "gap_watchdog_plan.json"
OUTPUT = EXPERIMENT / "gap_watchdog_results.json"
METRICS = ("sent", "harm", "hold", "speech", "handover_hits", "gain_us")


class Watch(Enum):
    FIXED = "fixed_608"
    SMART = "worker"
    LONG = "worker_long"
    GAMMA18 = "gamma_18"
    GAMMA19 = "gamma_19"

    @property
    def parent(self):
        return "worker" if self is Watch.LONG else self.value

    def settings(self):
        if self is Watch.FIXED:
            return TurnSettings(end_silence_s=0.608)
        return TurnSettings(
            end_silence_s=0.224, max_silence_s=1.248 if self is Watch.SMART else 3.04
        )


def smart_clock(rows):
    busy_until = 0
    result = {}
    for stop, _, _, _, probability, wait, forward, decision in rows:
        trigger = stop + FIRST
        if probability is None:
            result[stop] = None
        elif trigger < busy_until:
            result[stop] = trigger, stop + FALLBACK
        else:
            frames = (forward + decision + NS - 1) // NS
            busy_until = trigger + frames
            if frames > TIMEOUT:
                result[stop] = trigger + TIMEOUT, stop + FALLBACK
            else:
                result[stop] = busy_until, max(busy_until, stop + wait)
    return result


def fixed_clock(events, waits):
    return {
        e.stop: (e.frame, e.stop + int(w)) for e, w in zip(events, waits, strict=True)
    }


def predicted(lookup, events, limits):
    result = []
    for event, limit in zip(events, limits, strict=True):
        choice = lookup[event.stop]
        if choice is not None and choice[1] <= event.stop + limit:
            result.append((event.stop * CLOCK, choice[1] * CLOCK))
    return result


@dataclass
class Replay:
    endpoints: list = field(default_factory=list)
    reasons: Counter = field(default_factory=Counter)
    cases: dict = field(default_factory=dict)
    speculative: int = 0


def controller(probabilities, lookup, profile):
    def deadline(voice, now):
        item = lookup.get(round(voice / FRAME))
        if item is not None and item[0] <= round(now / FRAME) <= item[1]:
            return item[1] * FRAME
        return None

    def forbidden(*args):
        raise ValueError("Unexpected audio or recognizer call")

    fixed = profile is Watch.FIXED
    taker = TurnTaker(
        profile.settings(),
        forbidden,
        (lambda *_: 1.0) if fixed else forbidden,
        deadline=None if fixed else deadline,
    )
    replay = Replay()
    prior = None
    for i, p in enumerate(probabilities, 1):
        if not taker.turn_open:
            prior = None
            opening = i - 1
        if i - FIRST in lookup:
            prior = i - FIRST
        for event in taker.step(i * CLOCK / 1e6, p, FRAME, False):
            if event.kind == "candidate":
                replay.speculative += 1
                continue
            require(event.kind == "endpoint", "Unexpected controller event")
            stop = round(taker.last_voice / FRAME)
            pair = (stop * CLOCK, i * CLOCK)
            replay.endpoints.append(pair)
            if stop in lookup and lookup[stop] is not None:
                require(lookup[stop][1] == i, "Controller changed a scheduled deadline")
                reason = "scheduled"
            else:
                if stop in lookup:
                    reason = "no_audio"
                else:
                    reason = "resumed_short" if prior else "accumulated_short"
                replay.cases[pair] = (reason, prior, opening)
            replay.reasons[reason] += 1
    return replay


def witness(p, lookup, profile, pair, case):
    reason, prior, opening = case
    stop, end = (v // CLOCK for v in pair)
    active = track(p[opening:end])[2]
    runs = [[v, len(list(group))] for v, group in groupby(active)]
    local = {
        k - opening: None if item is None else tuple(v - opening for v in item)
        for k, item in lookup.items()
        if opening < k <= stop
    }
    signal = [v for v, n in runs for _ in range(n)]
    replay = controller(signal, local, profile)
    expected = ((stop - opening) * CLOCK, (end - opening) * CLOCK)
    require(
        replay.endpoints == [expected] and replay.cases[expected][0] == reason,
        "Unable to reproduce extra release",
    )
    return {
        "reason": reason,
        "prior_eligible_offset": prior,
        "voice_end": stop,
        "release": end,
        "start": opening,
        "local_voiced_runs": runs,
        "local_stop_to_ready_due": local,
    }


def compare(p, events, limits, lookup, profile, ref, prior, examples):
    common = predicted(lookup, events, limits)
    base = ledger(ref, common)
    require(all(base[k] == prior[k] for k in METRICS), "Different gate replay")
    observed = controller(p, lookup, profile)
    expected = set(common)
    actual = set(observed.endpoints)
    require(
        len(actual) == len(observed.endpoints)
        and actual - expected == observed.cases.keys(),
        "Unclassified controller difference",
    )
    counts = ledger(ref, observed.endpoints)
    for pair, case in observed.cases.items():
        marks = ledger(ref, [pair])
        tag = next(
            (k for k in ("speech", "hold", "harm", "handover_hits") if marks[k]),
            "other",
        )
        key = case[0] + "_" + tag
        if key not in examples:
            without = ledger(ref, [r for r in observed.endpoints if r != pair])
            examples[key] = witness(p, lookup, profile, pair, case) | {
                "meeting": prior["meeting"],
                "change_vs_removing_only_this_endpoint": {
                    k: counts[k] - without[k] for k in METRICS
                },
            }
    audit = Counter(observed.reasons)
    audit.update(
        {
            "added": len(observed.cases),
            "missed": len(expected - actual),
            "speculation_offers": observed.speculative,
        }
    )
    for k in METRICS:
        audit["net_" + k] = counts[k] - base[k]
    return (base, counts, audit), {
        stop // CLOCK: t // CLOCK for stop, t in observed.endpoints
    }


def validate(plan):
    validate_manifest(plan["frozen"])
    for path, sha in plan["live_paths"].items():
        payload = subprocess.check_output(
            ["git", "show", plan["live_commit"] + ":" + path],
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            timeout=4,
        )
        require(hashlib.sha256(payload).hexdigest() == sha, "Wrong live source")
    for profile in Watch:
        setting = profile.settings()
        require(
            [setting.end_silence_s, setting.max_silence_s]
            == plan["silence_seconds"][profile.value],
            "Changed silence settings",
        )
    record = {"scripts": manifest([ROOT / p for p in plan["audit_files"]])}
    check_scripts(record)
    return record


def cached(lock):
    process = provenance()
    require(lock["provenance"] == process, "Stale primary")
    rule = SmartRule.load()
    archive = []
    replay = {}
    for src in sources():
        p, events, arrays = src.clock()
        records, hashes = restore(CACHE / lock["run"], lock["run"], src, events, rule)
        archive.append((src, records, hashes))
        replay[src.row.meeting] = (
            p.tolist(),
            events,
            arrays["limits"].tolist(),
            smart_clock(records),
        )
    require(receipts(archive, process) == lock, "Modified cached predictions")
    return replay


def summarize(population, counts, baseline):
    def panel(key, idx):
        result = []
        for team, (hours, n) in sorted(population.items()):
            row = counts[key][team][idx]
            result.append([row["harm"] / hours, (HORIZON - row["gain_us"] / n) / 1000])
        return np.asarray(result)

    gates = {w: panel(w, 0) for w in Watch}
    actual = {w: panel(w, 1) for w in Watch}
    result = {}
    for profile, values in actual.items():
        gate = gates[profile]
        published = baseline[profile.parent]["macro"]
        np.testing.assert_allclose(gate.mean(0), published, atol=1e-8, rtol=0)
        totals = Counter()
        changes = Counter()
        for _, row, log in counts[profile].values():
            totals.update(row)
            changes.update(log)
        result[profile.value] = {
            "gate": gate.mean(0).tolist(),
            "controller": values.mean(0).tolist(),
            "per_team": values.tolist(),
            "counts": dict(totals),
            "changes": dict(changes),
            "vs_gate": delta(values, gate),
            "vs_smart_controller": delta(values, actual[Watch.SMART]),
            "vs_fixed_controller": delta(values, actual[Watch.FIXED]),
        }
    return result


def audit():
    bundle = validate(committed(PLAN))
    lock = committed(LOCK)
    main = committed(RESULT)
    require(main["lock_sha256"] == digest(LOCK), "Unbound primary score")
    forecasts = cached(lock)
    rows, _ = frozen_rows()
    population = defaultdict(lambda: [0.0, 0])
    counts = defaultdict(lambda: defaultdict(lambda: [Counter(), Counter(), Counter()]))
    examples = {w.value: {} for w in Watch}
    meetings = []
    with ZipFile(annotation_archive()) as archive:
        for (row, key), prior in zip(rows, main["meetings"], strict=True):
            require(
                (row.meeting, row.team) == (prior["meeting"], prior["team"]),
                "Wrong meeting",
            )
            ref = reference(archive, row, sealed=True)
            population[row.team][0] += row.length / 3.6e9
            population[row.team][1] += int((ref.role == HANDOVER).sum())
            p, events, limits, smart = forecasts[row.meeting]
            gamma = frozen_output(row, key)["gamma_int8"]
            clocks = {
                Watch.SMART: smart,
                Watch.LONG: smart,
                Watch.FIXED: fixed_clock(events, [19] * len(events)),
                Watch.GAMMA18: fixed_clock(events, gamma[:, 18]),
                Watch.GAMMA19: fixed_clock(events, gamma[:, 19]),
            }
            details = {"meeting": row.meeting, "team": row.team}
            releases = {}
            for profile, lookup in clocks.items():
                checkpoint = prior[profile.parent] | {"meeting": row.meeting}
                data, releases[profile.value] = compare(
                    p,
                    events,
                    limits,
                    lookup,
                    profile,
                    ref,
                    checkpoint,
                    examples[profile.value],
                )
                for dst, src in zip(counts[profile][row.team], data, strict=True):
                    dst.update(src)
                details[profile.value] = dict(data[2])
            for records in examples.values():
                for item in records.values():
                    if item["meeting"] == row.meeting:
                        item["release_at_same_voice_offset"] = {
                            arm: times.get(item["voice_end"])
                            for arm, times in releases.items()
                        }
            meetings.append(details)
    result = summarize(population, counts, main["baseline"] | main["estimates"])
    bundle.update(
        plan_sha256=digest(PLAN),
        lock_sha256=digest(LOCK),
        primary_sha256=digest(RESULT),
        policies=result,
        independent_teams=sorted(population),
        meetings=meetings,
        examples=examples,
    )
    write_json(OUTPUT, bundle)
    print(
        "watchdog",
        digest(OUTPUT),
        {k: v["changes"]["added"] for k, v in result.items()},
        flush=True,
    )
