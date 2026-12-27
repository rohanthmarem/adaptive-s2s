from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import product
from statistics import fmean
from zipfile import ZipFile

from reasoning_gap_data import (
    CLOCK,
    EXPERIMENT,
    HORIZON,
    annotation_archive,
    digest,
    require,
    sessions,
    write_json,
)
from reasoning_gap_external_data import COUNTS, committed, inventory
from reasoning_gap_external_metric import observe, summarize
from reasoning_gap_external_score import fdb_reference
from reasoning_gap_rearm import POLICIES
from reasoning_gap_rearm_data import LOCK, OUTPUT, PLAN, decoded, latched
from reasoning_gap_rearm_reference import Reference, words
from reasoning_gap_trigger import FIRST


def baseline(name):
    return name.split("_")[0] + "_live"


def quantile(ordered, fraction):
    if not ordered:
        return None
    position = (len(ordered) - 1) * fraction
    lo = int(position)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def tails(times):
    observed = sorted(v / 1000 for v in times if v is not None)
    return {
        "events": len(times),
        "no_release": len(times) - len(observed),
        "over_1600ms_if_observed": sum(t > 1600 for t in observed),
        "observed_ms": {str(p): quantile(observed, p / 100) for p in (50, 95, 99, 100)},
        "mean_capped_ms": fmean(
            (HORIZON if t is None else min(HORIZON, t)) / 1000 for t in times
        )
        if times
        else None,
    }


def transitions(paired):
    counters = Counter()
    for old, new in paired:
        if old is None:
            counters["gained" if new is not None else "both_unreached"] += 1
        elif new is None:
            counters["lost"] += 1
        elif new > old:
            counters["later"] += 1
            counters["later_over_one_packet"] += int(new - old > CLOCK)
        elif new < old:
            counters["earlier"] += 1
        else:
            counters["same"] += 1
    return dict(counters)


def paired(teams, a, b):
    gain = [a[t] - b[t] for t in teams]
    draws = sorted(sum(row) / len(teams) for row in product(gain, repeat=len(teams)))
    return {
        "baseline_minus_candidate": fmean(gain),
        "per_team": gain,
        "paired95": [quantile(draws, p) for p in (0.025, 0.975)],
    }


@dataclass
class Fate:
    counts: Counter = field(default_factory=Counter)
    next_any: list = field(default_factory=list)
    lower_bound: list = field(default_factory=list)
    evidence: list = field(default_factory=list)

    def add(self, original, revised, record, ref=None):
        changed = dict(revised)
        when = [v for _, v in revised]
        final = record["packets"]
        self.counts["baseline_endpoints"] += len(original)
        self.counts["new_voice_offsets"] += len(changed.keys() - dict(original).keys())
        for stop, old in original:
            new = changed.get(stop)
            if new == old:
                continue
            self.counts["different"] += 1
            self.counts["absent_at_offset"] += int(new is None)
            self.counts["deferred_at_offset"] += int(new is not None and new > old)
            i = bisect_left(when, old)
            later = when[i] if i < len(when) else None
            censored = later is None
            end = final if censored else later
            self.next_any.append(None if censored else (later - old) * CLOCK)
            self.lower_bound.append((end - old) * CLOCK)
            self.counts["no_later_release"] += int(censored)
            self.counts["over_8s_from_previous_voice"] += int(
                (end - stop) * CLOCK > 8_000_000
            )
            if ref is not None:
                tag = ref.label(old)
                self.counts["original_" + tag] += 1
                self.evidence.append(
                    {
                        "meeting": record["key"],
                        "stop": stop,
                        "old": old,
                        "old_label": tag,
                        "replacement": new,
                        "next_any": later,
                        "observed_until": end,
                    }
                )

    def report(self):
        return {
            "counts": dict(self.counts),
            "to_next_any_from_baseline": tails(self.next_any),
            "to_next_any_or_eof_lower_bound": tails(self.lower_bound),
            "changed_ami_offsets": self.evidence,
        }


@dataclass
class Arm:
    scores: dict = field(default_factory=lambda: defaultdict(Counter))
    times: dict = field(default_factory=lambda: defaultdict(list))
    changes: dict = field(default_factory=lambda: defaultdict(list))
    fate: Fate = field(default_factory=Fate)

    def add(self, record, name, ref, current, prior):
        counts, opportunities = current
        team = self.scores[record["team"]]
        team.update(counts)
        team["duration_us"] += record["length_us"]
        team["handover_count"] += len(opportunities["handover"])
        for kind, delays in opportunities.items():
            self.times[kind].extend(delays)
            self.changes[kind].extend(zip(prior[1][kind], delays, strict=True))
        policies = record["controllers"]
        self.fate.add(
            policies[baseline(name)]["endpoints"],
            policies[name]["endpoints"],
            record,
            ref,
        )

    def report(self, previous):
        units = sorted(self.scores)
        require(len(units) == 5, "Expected five independent teams")
        functions = {
            "harm_per_hour": lambda r: 3.6e9 * r["harm"] / r["duration_us"],
            "capped_ms": lambda r: (
                (HORIZON - r["gain_us"] / r["handover_count"]) / 1000
            ),
        }
        overall = {}
        for metric, fn in functions.items():
            values = {t: fn(self.scores[t]) for t in units}
            control = {t: fn(previous.scores[t]) for t in units}
            overall[metric] = {
                "macro": fmean(values.values()),
                **paired(units, control, values),
            }
        overall.update(
            counts=dict(sum(self.scores.values(), Counter())),
            teams={t: dict(self.scores[t]) for t in units},
            latency={
                k: tails(v) | {"paired": transitions(self.changes[k])}
                for k, v in self.times.items()
            },
            changed_endpoints=self.fate.report(),
        )
        return overall


def verify_baselines(reports):
    old = committed(EXPERIMENT / "gap_watchdog_results.json")["policies"]
    fields = (
        "sent",
        "hold",
        "speech",
        "harm",
        "hold_same_act",
        "handover_hits",
        "gain_us",
    )
    for arm in (18, 19):
        now = reports[f"gamma{arm}_live"]
        prior = old[f"gamma_{arm}"]
        for key in fields:
            require(
                now["counts"].get(key, 0) == prior["counts"].get(key, 0),
                "Different " + key,
            )
        for j, metric in enumerate(("harm_per_hour", "capped_ms")):
            require(
                abs(now[metric]["macro"] - prior["controller"][j]) < 1e-8,
                "Controller team means differ",
            )


def ami(path):
    arms = {name: Arm() for name in POLICIES}
    coverage = Counter()
    original = committed(EXPERIMENT / "gap_smart_ami_results.json")
    with ZipFile(annotation_archive()) as archive:
        for row, record in zip(sessions("test"), decoded(path), strict=True):
            require(
                (row.meeting, row.team, row.length)
                == (record["key"], record["team"], record["length_us"]),
                "Wrong AMI join",
            )
            ref = Reference.build(words(archive, row), row.length)
            coverage.update(ref.coverage(record["stops"]))
            scores = {
                k: ref.score(item["endpoints"])
                for k, item in record["controllers"].items()
            }
            for k, arm in arms.items():
                arm.add(record, k, ref, scores[k], scores[baseline(k)])
    reports = {k: arm.report(arms[baseline(k)]) for k, arm in arms.items()}
    verify_baselines(reports)
    expected = original["opportunities"]["handover"]
    require(
        sum(coverage.values()) == expected["gaps"]
        and coverage["no_trigger"] == expected["no_trigger"],
        "Mismatched opportunity counts",
    )
    return {"coverage": dict(coverage), "policies": reports}


def footprint(before, after, end):
    first = {t for _, t in before if t * CLOCK <= end}
    next_ = {t for _, t in after if t * CLOCK <= end}
    return Counter(
        clips=1,
        any_removed=int(bool(first - next_)),
        any_added=int(bool(next_ - first)),
        all_lost=int(bool(first) and not next_),
        already_no_release=int(not first),
        no_release=int(not next_),
        differed=int(first != next_),
        final_release_removed=int(bool(first) and max(first) not in next_),
    )


def external(path):
    fdb = defaultdict(list)
    native, padded = defaultdict(Counter), defaultdict(Counter)
    livekit, unique = defaultdict(Fate), set()
    observed = Counter()
    for clip, record in zip(inventory(), decoded(path), strict=True):
        require(
            (clip.key, clip.sha256, clip.us)
            == (record["key"], record["pcm"], record["length_us"]),
            "Different external input",
        )
        observed[clip.source] += 1
        policies = record["controllers"]
        if clip.source == "fdb":
            ref = fdb_reference(clip)
            checks = [(s + FIRST) * CLOCK for s in record["stops"]]
            for k, prediction in policies.items():
                releases = [t * CLOCK for _, t in prediction["endpoints"]]
                fdb[k].append(observe(ref, releases, checks, True))
        else:
            unique.add(clip.sha256)
            for k, prediction in policies.items():
                before = policies[baseline(k)]["endpoints"]
                current = prediction["endpoints"]
                native[k].update(footprint(before, current, clip.us))
                padded[k].update(footprint(before, current, record["packets"] * CLOCK))
                livekit[k].add(before, current, record)
    require(observed == COUNTS, "Incomplete external replay")
    reports = {}
    for k in POLICIES:
        reference = fdb[baseline(k)]
        logs = fdb[k]
        reports[k] = {
            "fdb": summarize(logs),
            "paired_end": transitions(
                (a.delay, b.delay) for a, b in zip(reference, logs, strict=True)
            ),
            "additional_hold_cuts": sum(
                max(0, b.false - a.false) for a, b in zip(reference, logs, strict=True)
            ),
            "livekit_native": dict(native[k]),
            "livekit_padded": dict(padded[k]),
            "livekit_padded_changes": livekit[k].report(),
        }
    return {
        "counts": dict(observed),
        "livekit_unique": len(unique),
        "policies": reports,
    }


def assess(report, control, probes):
    totals = report["counts"]
    before = control["counts"]
    safety = all(totals.get(k, 0) < before[k] for k in ("harm", "speech"))
    safety &= all(
        report["teams"][t].get(k, 0) <= c.get(k, 0)
        for t, c in control["teams"].items()
        for k in ("harm", "speech", "hold_same_act")
    )
    fate = report["changed_endpoints"]["counts"]
    obligations = {
        "team_delay": all(v >= -1e-8 for v in report["capped_ms"]["per_team"]),
        "served_gaps": all(
            not x["paired"].get("lost", 0) for x in report["latency"].values()
        ),
        "unresolved_8s": not fate.get("over_8s_from_previous_voice", 0),
        "unresolved_eof": not fate.get("no_later_release", 0),
        "fdb": not any(
            probes["paired_end"].get(k, 0) for k in ("lost", "later_over_one_packet")
        )
        and probes["additional_hold_cuts"] == 0,
        "livekit": probes["livekit_native"]["any_removed"] == 0,
    }
    return {
        "safety": safety,
        "obligations": obligations,
        "pass": safety and all(obligations.values()),
    }


def score():
    files = latched()
    continuous = ami(files["ami"])
    other = external(files["external"])
    admission = {
        k: assess(
            continuous["policies"][k],
            continuous["policies"][baseline(k)],
            other["policies"][k],
        )
        for k in POLICIES
        if k != baseline(k)
    }
    result = {
        "plan_sha256": digest(PLAN),
        "lock_sha256": digest(LOCK),
        "ami": continuous,
        "external": other,
        "gates": admission,
    }
    write_json(OUTPUT, result)
    print("scored", digest(OUTPUT), admission, flush=True)
