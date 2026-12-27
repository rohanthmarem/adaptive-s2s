import hashlib
import wave
from bisect import bisect_right
from collections import Counter, defaultdict
from concurrent.futures import Future
from zipfile import ZipFile

import numpy as np
from reasoning_gap_data import (
    CLOCK,
    HORIZON,
    annotation_archive,
    checked,
    digest,
    require,
    write_json,
)
from reasoning_gap_external_data import LOCK as PRIOR_TIMING
from reasoning_gap_external_data import committed
from reasoning_gap_match import BASELINE, COSTS, matched
from reasoning_gap_reference import (
    BACKCHANNEL,
    HANDOVER,
    HOLD_LIMIT,
    RESUME,
    SUPPORT,
    reference,
)
from reasoning_gap_replay import measure
from reasoning_gap_score import SENSITIVITY, Group, delta, values
from reasoning_gap_smart_ami import (
    CACHE,
    LOCK,
    RESULT,
    SPEC,
    pcm32,
    provenance,
    receipts,
    restore,
    sources,
    validate_audio,
)
from reasoning_gap_smart_live import PACKET, STEP_MS, SmartDeadline, SmartRule
from reasoning_gap_study import SCORES, frozen_output, frozen_rows

NS = STEP_MS * 1_000_000
NOMINAL = (
    "smart_fit",
    "smart_cap",
    "short",
    "smart_burst_rule",
    "smart_burst_search",
    "rotated",
)
NAMES = (*NOMINAL, "worker")
CURVES = ("fixed", "vad", "gamma_int8", "raw")
POINTS = {
    "fixed_608": ("fixed", BASELINE),
    "gamma_18": ("gamma_int8", 18),
    "gamma_19": ("gamma_int8", 19),
}


class PlaybackFuture(Future):
    def __init__(self, timer, output):
        super().__init__()
        self.timer = timer
        self.output = output
        self.set_running_or_notify_cancel()

    def done(self):
        if not super().done() and self.timer() >= self.output[-1]:
            self.set_result(self.output)
        return super().done()


class Playback:
    def __init__(self, probabilities, records):
        self.vad = iter(probabilities.tolist())
        self.frame = 0
        self.index = {r[0] + 7: r for r in records}
        self.submitted = 0

    def timer(self):
        return self.frame * NS

    def feed(self, _):
        self.frame += 1
        return next(self.vad)

    def submit(self, fn, predict, x, timer):
        row = self.index[self.frame]
        require(
            row[3] == hashlib.sha256(x).hexdigest() and row[4] is not None,
            "Live prefix differs from model input",
        )
        self.submitted += 1
        return PlaybackFuture(
            timer, (row[4], self.timer(), self.timer() + row[6] + row[7])
        )


def worker(source, probabilities, records):
    replay = Playback(probabilities, records)
    with (
        wave.open(str(source.row.audio), "rb") as handle,
        SmartDeadline(replay, None, executor=replay, timer=replay.timer) as gate,
    ):
        validate_audio(handle, source)
        channels = handle.getnchannels()
        for i in range(0, source.row.count, 256):
            size = min(source.row.count - i, 256)
            samples = pcm32(handle.readframes(size * PACKET), channels)
            for frame in samples.reshape(size, PACKET):
                gate.feed(frame)
        report = gate.report()
    counters = Counter(stale=report["stale_jobs"], submitted=report["submitted"])
    releases = []
    for request, record in zip(report["smart_requests"], records, strict=True):
        stop, left, right, _, _, wait, *_ = record
        require(
            (request["voice_end_ms"], request["left"], request["right"])
            == (stop * STEP_MS, left, right),
            "Streaming window clock mismatch",
        )
        status = request["status"]
        counters[status] += 1
        counters["requests"] += 1
        counters["cancelled_after_choice"] += int(
            "cancelled_ms" in request and "wait_ms" in request
        )
        if status == "smart":
            require(request["wait_ms"] == wait * STEP_MS, "Exported delay differs")
            counters["late"] += int(request["late_ms"] > 0)
        elif status == "no_audio":
            require(wait is None, "Missing audio decision")
        else:
            require(
                status in ("timeout", "worker_busy", "cancelled", "pending"),
                "Unexpected worker error",
            )
        if "release_ms" in request:
            counters["released"] += 1
            releases.append((stop * CLOCK, request["release_ms"] * 1000))
    require(
        replay.submitted == counters["submitted"]
        and [
            d["release_ms"] * 1000
            for d in report["decisions"]
            if d["release_ms"] is not None
        ]
        == [t for _, t in releases],
        "Worker release ledger mismatch",
    )
    return releases, counters


def join():
    lock = committed(LOCK)
    record = provenance()
    require(lock["provenance"] == record, "Changed forecast process")
    rule = SmartRule.load()
    completed = []
    forecasts = {}
    counts = Counter()
    for source in sources():
        probabilities, events, arrays = source.clock()
        records, files = restore(CACHE / lock["run"], lock["run"], source, events, rule)
        completed.append((source, records, files))
        emitted, telemetry = worker(source, probabilities, records)
        counts.update(telemetry)
        forecasts[source.row.meeting] = (arrays, policies(events, records), emitted)
    require(receipts(completed, record) == lock, "Altered frozen predictions")
    return lock, forecasts, counts


def policies(events, records):
    threshold, fast, slow, short_slow = SPEC["controls"]["burst_search"]
    waits = {name: [] for name in NOMINAL}
    for event, item in zip(events, records, strict=True):
        p = item[4]
        short = event.count < 32
        waits["smart_fit"].append(item[5])
        waits["short"].append(31 if short else 19)
        if p is None:
            for k in ("smart_cap", "smart_burst_rule", "smart_burst_search"):
                waits[k].append(None)
            continue
        waits["smart_cap"].append(7 if p >= 0.5 else 31)
        levels = (11, 19, 35) if short else (7, 15, 27)
        waits["smart_burst_rule"].append(
            levels[0 if p >= 0.85 else 1 if p >= 0.5 else 2]
        )
        good, bad = (19, short_slow) if short else (fast, slow)
        waits["smart_burst_search"].append(good if p >= threshold else bad)
    v = waits["smart_fit"]
    k = len(v) // 2
    waits["rotated"] = v[k:] + v[:k]
    return waits


def schedule(stops, limits, waits):
    return [
        (int(stop) * CLOCK, (int(stop) + delay) * CLOCK)
        for stop, limit, delay in zip(stops, limits, waits, strict=True)
        if delay is not None and delay <= limit
    ]


def ledger(ref, releases):
    starts, ends = ref.gaps.start.tolist(), ref.gaps.end.tolist()
    voiced, quiet = ref.speech.start.tolist(), ref.speech.end.tolist()
    out = Counter()
    previous = -1
    for stop, time in releases:
        out["sent"] += 1
        i = bisect_right(starts, time) - 1
        if i < 0 or ends[i] <= time:
            j = bisect_right(voiced, time) - 1
            out["speech" if j >= 0 and time < quiet[j] else "edge"] += 1
            out["harm"] += 1
            continue
        duplicate = i == previous
        previous = i
        supported = abs(stop - starts[i]) <= SUPPORT
        valid = supported and not duplicate
        duration = ends[i] - starts[i]
        hold = bool(ref.role[i] == RESUME and duration <= HOLD_LIMIT)
        out["all_gap"] += 1
        out["duplicate"] += int(duplicate)
        out["unsupported"] += int(not supported)
        out["supported_first"] += int(valid)
        out["hold"] += int(hold)
        out["hold_same_act"] += int(hold and ref.same_act[i])
        out["hold_after_filler"] += int(hold and ref.previous_filler[i])
        out["backchannel"] += int(ref.role[i] == BACKCHANNEL)
        out["harm"] += int(not valid or hold)
        delay = time - starts[i]
        if valid and ref.role[i] == HANDOVER:
            out["handover_hits"] += 1
            out["handover_on_time"] += int(delay < HORIZON)
            out["hit_delay_us"] += delay
            out["gain_us"] += max(0, HORIZON - delay)
        if valid and duration >= HORIZON:
            out["idle_hits"] += 1
            out["idle_gain_us"] += max(0, HORIZON - delay)
    return out


def crosscheck(ref, stops, limits, waits):
    mask = np.array([x is not None for x in waits], dtype=bool)
    selected = np.asarray([x for x in waits if x is not None], dtype=np.int64)
    if not selected.size:
        return Counter()
    raw = measure(ref, stops[mask], limits[mask], selected[:, None])
    counts = Counter({k: int(v[0]) for k, v in raw.items()})
    independent = ledger(ref, schedule(stops, limits, waits))
    for key in (
        "sent",
        "harm",
        "gain_us",
        "hold",
        "hold_same_act",
        "speech",
        "edge",
        "unsupported",
        "duplicate",
        "handover_hits",
        "hit_delay_us",
        "backchannel",
        "idle_gain_us",
    ):
        require(counts[key] == independent[key], f"Independent {key} mismatch")
    return counts


def evaluate(forecasts):
    groups = defaultdict(Group)
    outcomes = defaultdict(lambda: {name: Counter() for name in NAMES})
    meetings = []
    hist = defaultdict(Counter)
    rows, chosen = frozen_rows()
    require(
        chosen["gamma_int8"]
        == {"harm_per_hour": ["gamma_int8", 18], "delay_ms": ["gamma_int8", 19]},
        "Wrong frozen Gamma points",
    )
    with ZipFile(annotation_archive()) as archive:
        for row, key in rows:
            data, waits, emitted = forecasts[row.meeting]
            stops, limits = data["stops"], data["limits"]
            ref = reference(archive, row, sealed=True)
            controls = frozen_output(row, key)
            del controls["filler"]
            team = groups[row.team]
            team.add(row, ref, stops, limits, controls)
            summary = {
                "meeting": row.meeting,
                "team": row.team,
                "triggers": len(stops),
                "recording_us": row.length,
                "handovers": int((ref.role == HANDOVER).sum()),
            }
            for name in NAMES:
                if name == "worker":
                    counts = ledger(ref, emitted)
                else:
                    counts = crosscheck(ref, stops, limits, waits[name])
                    hist[name].update(
                        str(w * 32) if w is not None else "no_audio"
                        for w in waits[name]
                    )
                outcomes[row.team][name].update(counts)
                if name in ("smart_fit", "worker"):
                    summary[name] = {
                        k: counts[k]
                        for k in (
                            "sent",
                            "harm",
                            "hold",
                            "speech",
                            "handover_hits",
                            "gain_us",
                        )
                    }
            for name, (arm, index) in POINTS.items():
                controls_ledger = ledger(
                    ref, schedule(stops, limits, controls[arm][:, index].tolist())
                )
                summary[name] = {
                    k: controls_ledger[k]
                    for k in (
                        "sent",
                        "harm",
                        "hold",
                        "speech",
                        "handover_hits",
                        "gain_us",
                    )
                }
            meetings.append(summary)
    return groups, outcomes, meetings, hist


def point(counts, team, variant=None):
    role = variant if variant in ("sustained", "idle") else "handover"
    n = team.coverage[role]["gaps"]
    gain = (
        counts["idle_gain_us"]
        if variant == "idle"
        else counts.get(f"gain_{variant}_us", counts["gain_us"])
    )
    harm = counts.get(f"harm_{variant}", counts["harm"])
    require(team.time > 0 and n > 0 and 0 <= gain <= n * HORIZON, "Bad denominator")
    return [3_600_000_000 * harm / team.time, (HORIZON - gain / n) / 1000]


def matrices(groups, outcomes):
    names = sorted(groups)
    teams = [groups[k] for k in names]
    curves = {k: np.stack([g.curve(k) for g in teams]) for k in CURVES}
    estimates = {
        name: np.asarray([point(outcomes[k][name], groups[k]) for k in names])
        for name in NAMES
    }
    checked(SCORES, SPEC["held_parent_result_sha256"])
    prior = committed(SCORES)["test"]
    for i, team in enumerate(teams):
        published = prior["teams"][i]
        require(
            team.candidates == published["triggers"]
            and team.time == published["recording_us"]
            and team.coverage["handover"] == published["handovers"]
            and team.coverage["hold"] == published["holds"],
            "Unmatched AMI coverage",
        )
        for name, panel in curves.items():
            np.testing.assert_allclose(
                panel[i], published["curves"][name], atol=6e-9, rtol=0
            )
    return teams, curves, estimates, prior


def operating_points(teams, curves, estimates, outcomes):
    references = {name: curves[k][:, j] for name, (k, j) in POINTS.items()}
    details = {}
    for name, panel in estimates.items():
        counts = sum((r[name] for r in outcomes.values()), Counter())
        item = {
            "macro": panel.mean(0).tolist(),
            "per_team": panel.tolist(),
            "counts": dict(counts),
            "conditional_hit_delay_ms": counts["hit_delay_us"]
            / 1000
            / counts["handover_hits"]
            if counts["handover_hits"]
            else None,
            "handover_misses": sum(g.coverage["handover"]["gaps"] for g in teams)
            - counts["handover_hits"],
            "vs_reference": {k: delta(panel, v) for k, v in references.items()},
        }
        if name in ("smart_fit", "worker"):
            item["matched"] = {
                k: {cost: matched(panel, sweep, cost) for cost in COSTS}
                for k, sweep in curves.items()
            }
            item["vs_additional"] = {
                k: delta(panel, q) for k, q in estimates.items() if k != name
            }
        details[name] = item
    return details


def sensitivities(groups, outcomes):
    result = {}
    for variant in SENSITIVITY:
        if variant in ("idle", "sustained") and any(
            g.coverage[variant]["gaps"] == 0 for g in groups.values()
        ):
            continue
        candidate = np.array(
            [
                point(outcomes[k]["smart_fit"], groups[k], variant)
                for k in sorted(groups)
            ]
        )
        result[variant] = {
            "macro": candidate.mean(0).tolist(),
            "vs_reference": {
                name: delta(
                    candidate,
                    np.array(
                        [groups[k].curve(arm, variant)[index] for k in sorted(groups)]
                    ),
                )
                for name, (arm, index) in POINTS.items()
            },
        }
    return result


def criterion(details, baseline):
    primary = details["smart_fit"]
    comparisons = [primary["matched"][a][c] for a in ("fixed", "vad") for c in COSTS]
    after = primary["counts"].get("hold_same_act", 0)
    before = baseline["fixed_608"]["counts"]["hold_same_act"]
    return {
        "same_act_candidate_fixed608": [after, before],
        "pass": after <= before
        and all(
            z["infeasible"] == 0 and z["paired95_feasible"][0] > 0 for z in comparisons
        ),
    }


def costs(lock):
    historical = committed(PRIOR_TIMING)["timing_original_only"]
    rates = {k: v["mean_ms"] for k, v in historical.items() if k.endswith("_total")}
    total = SPEC["inputs"]["packets"]
    projected = {k: v * total / 1000 for k, v in rates.items()}
    for key in ("smart_fit", "smart_cap", "smart_burst_rule", "smart_burst_search"):
        projected[key] = projected["fixed_608_total"] + lock["smart_ms"]["total_s"]
    projected["smart_fit"] += lock["calibration_ms"]["total_s"]
    return {
        "observed_forward_and_calibration_s": lock["combined_ms"]["total_s"],
        "previous_ms_per_packet": rates,
        "estimated_s_prior_frontend_plus_AMI_checks": projected,
    }


def score():
    lock, forecasts, telemetry = join()
    groups, outcomes, meetings, hist = evaluate(forecasts)
    teams, curves, estimates, prior = matrices(groups, outcomes)
    details = operating_points(teams, curves, estimates, outcomes)
    baselines = {
        name: values(teams, arm, index) for name, (arm, index) in POINTS.items()
    }
    for name, (arm, index) in POINTS.items():
        baselines[name]["macro"] = curves[arm][:, index].mean(0).tolist()
    report = {
        "lock_sha256": digest(LOCK),
        "prior_sha256": digest(SCORES),
        "units": COSTS,
        "delta_direction": "positive_favors_candidate",
        "independent_teams": sorted(groups),
        "meetings": meetings,
        "opportunities": {
            k: prior["coverage"][k]
            for k in ("hold", "handover", "backchannel", "idle", "sustained")
        },
        "expected_trigger_count": SPEC["inputs"]["candidates"],
        "histograms": dict(hist),
        "worker_trace": dict(telemetry),
        "costs": costs(lock),
        "prior_control_parity": list(curves),
        "baseline": baselines,
        "estimates": details,
        "criterion": criterion(details, baselines),
        "sensitivity": sensitivities(groups, outcomes),
    }
    write_json(RESULT, report)
    print("score", digest(RESULT), report["criterion"], flush=True)
