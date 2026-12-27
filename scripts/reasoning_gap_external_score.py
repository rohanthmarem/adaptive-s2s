import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import fsum

from reasoning_gap_data import (
    EXPERIMENT,
    ROOT,
    digest,
    fingerprint,
    manifest,
    require,
    write_json,
)
from reasoning_gap_external_data import (
    AUDIT,
    BENCH,
    COUNTS,
    FIRST_ID,
    LOCK,
    PIN,
    RESULT,
    ROOT_FDB,
    committed,
    inventory,
    rows,
    verify,
    verify_fdb,
)
from reasoning_gap_external_metric import (
    ARMS,
    BUCKET_LABELS,
    MAIN,
    POST,
    Reference,
    Span,
    auc,
    distribution,
    observe,
    paired,
    summarize,
)
from reasoning_gap_external_store import KINDS, check_scripts, provenance, read
from reasoning_gap_trigger import FIRST

CONTROL_FILE = EXPERIMENT / "gap_external_controls.json"
GATE_FILE = EXPERIMENT / "gap_external_gate.json"
NULL = json.loads(CONTROL_FILE.read_bytes())["timing_only_null"]


@dataclass(frozen=True, slots=True)
class Trace:
    releases: dict
    waits: dict
    shared: tuple
    smart: tuple
    probability: list

    def checks(self, arm):
        return self.smart if arm == "smart" else self.shared


def unpack(gate, smart, duration):
    releases = {
        k: tuple(t * 1000 for t in values)
        for k, values in (gate["releases_ms"] | smart["releases_ms"]).items()
    }
    for times in releases.values():
        require(
            tuple(sorted(set(times))) == times
            and all(
                0 < stamp <= duration + POST and stamp % 32000 == 0 for stamp in times
            ),
            "Bad release clock",
        )
    waits = gate["waits"] | smart["waits"]
    shared = tuple((s + FIRST) * 32000 for s in gate["stops"])
    actual = tuple(i * 32000 for i in smart["first_checks"])
    require(
        set(releases) == set(ARMS)
        and set(waits) == set(ARMS) - {"smart"}
        and all(len(v) == len(shared) for v in waits.values())
        and len(shared) == len(smart["matched_p"]),
        "Arm or trigger mismatch",
    )
    return Trace(releases, waits, shared, actual, smart["matched_p"])


def seal_gate():
    record = provenance()
    check_scripts(record)
    run = fingerprint(record)
    committed(AUDIT)
    traces, unique = {}, {}
    totals = {"ticks": 0, "packets": 0}
    for clip in inventory():
        item = read("gate", clip, run)
        traces[clip.key] = item["hash"]
        require(
            unique.setdefault(clip.sha256, item["hash"]) == item["hash"],
            "Inconsistent duplicate",
        )
        for field in totals:
            totals[field] += item["trace"][field]
        if clip.pilot:
            require(
                item["hash"] == read("gate", clip, run, pilot=True)["hash"],
                "Changed pilot",
            )
    write_json(
        GATE_FILE,
        {
            "provenance": record,
            "counts": COUNTS,
            "pipeline_hash": run,
            "distinct_pcm": len(unique),
            "trace_manifest_sha256": fingerprint(traces),
            "clocks": totals,
        },
    )
    print(digest(GATE_FILE))


def locked_predictions(clips):
    lock = committed(LOCK)
    earlier = committed(GATE_FILE)
    verify()
    require(
        lock["provenance"] == provenance()
        and lock["pipeline_hash"] == fingerprint(provenance()),
        "Prediction provenance changed",
    )
    hashes, decisions = {}, {}
    for clip in clips:
        gate, smart = (read(k, clip, lock["pipeline_hash"]) for k in KINDS)
        require(smart["parent"] == gate["hash"], "Wrong common VAD")
        hashes[clip.key] = [gate["hash"], smart["hash"]]
        decisions[clip.key] = unpack(gate["trace"], smart["trace"], clip.us)
    require(
        fingerprint(hashes) == lock["trace_manifest_sha256"], "Prediction lock mismatch"
    )
    require(
        earlier["pipeline_hash"] == lock["pipeline_hash"]
        and fingerprint({key: pair[0] for key, pair in hashes.items()})
        == earlier["trace_manifest_sha256"],
        "Independent gate lock mismatch",
    )
    return decisions


def us(seconds):
    return round(float(seconds) * 1_000_000)


def fdb_reference(clip):
    folder = ROOT_FDB / str(clip.index + FIRST_ID)
    pauses = json.loads((folder / "pause.json").read_bytes())
    tokens = json.loads((folder / "transcription.json").read_bytes())
    require(len(pauses) == 1 and pauses[0]["text"] == "[PAUSE]", "Unknown FDB hold")
    holds = tuple(Span(*(us(t) for t in p["timestamp"])) for p in pauses)
    end = Span(us(tokens[-1]["timestamp"][1]), clip.us)
    return Reference("fdb", "synthetic", clip.us, holds, end)


def livekit_reference(clip, row):
    require(
        row["language"] == "en"
        and row["cohort"] in BENCH["expected_cohorts"]
        and abs(us(row["duration"]) - clip.us) <= 64,
        f"Wave and label mismatch {clip.key}",
    )
    holds = []
    end = None
    for item in row["silence_spans"]:
        require(
            end is None and item["label"] in ("hold", "eot"), "Unexpected LiveKit label"
        )
        stop = us(item["end"])
        if abs(stop - clip.us) <= 64:
            stop = clip.us
        span = Span(us(item["start"]), stop)
        if item["label"] == "hold":
            holds.append(span)
        else:
            end = span
    require(end is not None or row["cohort"] == "short_turns", "Unexpected missing end")
    return Reference("livekit", row["cohort"], clip.us, tuple(holds), end)


def references(clips):
    require(verify_fdb() == committed(AUDIT)["fdb_integrity"], "Changed FDB labels")
    refs = {c.key: fdb_reference(c) for c in clips if c.source == "fdb"}
    english = [c for c in clips if c.source == "livekit"]
    ids = []
    labels = rows(["id", "language", "duration", "cohort", "silence_spans"])
    for clip, row in zip(english, labels, strict=True):
        ids.append(row["id"])
        refs[clip.key] = livekit_reference(clip, row)
    require(
        Counter(refs[c.key].cohort for c in english) == BENCH["expected_cohorts"]
        and sum(refs[c.key].end is None for c in english)
        == BENCH["expected_truncated_hold_only"],
        "Unexpected English cohort",
    )
    return refs, len(set(ids))


def discrimination(items, horizon=None):
    groups = {"hold": [], "end": []}
    absent = Counter()
    smart_absent = Counter()
    for ref, trace in items:
        spans = [("hold", s) for s in ref.holds]
        if ref.end is not None:
            spans.append(("end", ref.endpoint(ref.primary_postroll)))
        for kind, span in spans:
            if horizon is not None and span.length < horizon:
                continue
            eof = ref.duration + (POST if kind == "end" and ref.primary_postroll else 0)
            limit = span.stop if horizon is None else span.start + horizon
            j = span.first(trace.smart, eof)
            if j is None or trace.smart[j] > limit:
                smart_absent[kind] += 1
            i = span.first(trace.shared, eof)
            if i is None or trace.shared[i] > limit:
                absent[kind] += 1
                continue
            scores = {
                k: -32 * v[i]
                for k, v in trace.waits.items()
                if not k.startswith("fixed_")
            }
            scores["smart_probability"] = trace.probability[i]
            scores["earlier_check"] = -(trace.shared[i] - span.start)
            groups[kind].append(scores)
    positive, negative = groups["end"], groups["hold"]
    result = {
        k: {
            "eligible": len(v) + absent[k],
            "shared_checked": len(v),
            "smart_checked": len(v) + absent[k] - smart_absent[k],
            "first_shared_delay_ms": distribution(
                [-r["earlier_check"] / 1000 for r in v]
            ),
        }
        for k, v in groups.items()
    }
    result["conditional_auc"] = (
        {
            name: auc([s[name] for s in positive], [s[name] for s in negative])
            for name in positive[0]
            if negative
        }
        if positive
        else {}
    )
    return result


def hold_strata(items, arms):
    counts = {
        key: {
            "n": 0,
            "shared_checked": 0,
            "smart_checked": 0,
            "failed": dict.fromkeys(arms, 0),
        }
        for key in BUCKET_LABELS
    }
    for ref, trace in items:
        for hold in ref.holds:
            row = counts[hold.bucket]
            row["n"] += 1
            row["shared_checked"] += hold.first(trace.shared, ref.duration) is not None
            row["smart_checked"] += hold.first(trace.smart, ref.duration) is not None
            for arm in arms:
                row["failed"][arm] += (
                    hold.first(trace.releases[arm], ref.duration) is not None
                )
    return counts


def outcome_rates(item):
    return {
        "failed_hold_fraction": item["failed_holds"] / item["n_holds"]
        if item["n_holds"]
        else None,
        "premature_rows_fraction": item["premature_rows"] / item["rows"],
        "missed_ends_fraction": item["missed_ends"] / item["n_ends"]
        if item["n_ends"]
        else None,
        "mean_capped_ms": item["mean_capped_ms"],
        "clean_rows_fraction": item["clean_by_1600"] / item["rows"],
    }


def wait_mix(summary, arm, counts):
    rates = outcome_rates(summary[arm])
    total = sum(counts.values())
    expected = {}
    delta = {}
    if total:
        for name, actual in rates.items():
            if actual is None:
                continue
            expected[name] = (
                fsum(
                    outcome_rates(summary[f"fixed_{ms}"])[name] * n
                    for ms, n in counts.items()
                )
                / total
            )
            delta[name] = actual - expected[name]
    return {
        "wait_histogram_ms": dict(counts),
        "timing_only": expected,
        "observed_minus_timing_only": delta,
    }


def panel(items, detail):
    arms = ARMS if detail else MAIN
    summary = {}
    by_policy = {}
    for arm in arms:
        outcomes = [
            observe(r, t.releases[arm], t.checks(arm), r.primary_postroll)
            for r, t in items
        ]
        by_policy[arm] = outcomes
        summary[arm] = summarize(outcomes)
        if arm in MAIN:
            for key, alternative, early in (
                ("alternate_end_view", True, 0),
                ("allow_128ms_early", False, 128000),
            ):
                secondary = [
                    observe(
                        r,
                        t.releases[arm],
                        t.checks(arm),
                        r.primary_postroll != alternative,
                        early,
                    )
                    for r, t in items
                ]
                metrics = summarize(secondary)
                summary[arm][key] = {
                    k: metrics[k]
                    for k in (
                        "premature_rows",
                        "missed_ends",
                        "time_to_first_end_release_ms",
                        "mean_capped_ms",
                        "clean_by_1600",
                        "no_end_check",
                    )
                }
    report = {
        "primary_end_view": "uniform_postroll"
        if items[0][0].primary_postroll
        else "original",
        "labels": {
            "hold_lengths_ms": distribution(
                [s.length / 1000 for r, _ in items for s in r.holds]
            ),
            "original_end_lengths_ms": distribution(
                [r.end.length / 1000 for r, _ in items if r.end]
            ),
        },
        "policies": summary,
        "hold_lengths": hold_strata(items, arms),
        "coverage_and_ranking": {
            "all": discrimination(items),
            "at_200ms": discrimination(items, 200000),
            "at_500ms": discrimination(items, 500000),
        },
    }
    if detail:
        report["marginal_wait_null"] = {
            arm: wait_mix(
                summary, arm, Counter(32 * w for _, t in items for w in t.waits[arm])
            )
            for arm in NULL["arms"]
        }
        report["row_paired"] = {
            f"{a}_minus_{b}": paired(by_policy[a], by_policy[b])
            for a in ("gamma_18", "gamma_19")
            for b in ("fixed_608", "smart", "short", "raw_19")
        }
        report["chosen_wait_ms"] = {
            arm: dict(
                sorted(
                    Counter(
                        32 * w
                        for r, t in items
                        for when, w in zip(t.shared, t.waits[arm], strict=True)
                        if when <= r.duration
                    ).items()
                )
            )
            for arm in ("gamma_18", "gamma_19", "raw_19", "short")
        }
    return report


def duplicate_audit(groups):
    repeated = [group for group in groups.values() if len(group) > 1]
    return {
        "pcm_groups": len(groups),
        "repeated_groups": len(repeated),
        "rows_in_repeated_groups": sum(map(len, repeated)),
        "different_spans": sum(
            len({(r.holds, r.end) for r, _ in group}) > 1 for group in repeated
        ),
        "end_vs_truncated_conflict": sum(
            len({r.end is None for r, _ in group}) > 1 for group in repeated
        ),
        "cohort_mixture": sum(
            len({r.cohort for r, _ in group}) > 1 for group in repeated
        ),
    }


def score():
    require(committed(CONTROL_FILE)["plan_sha256"] == PIN, "Changed controls")
    clips = inventory()
    predictions = locked_predictions(clips)
    refs, unique_ids = references(clips)
    views = defaultdict(list)
    pcm = defaultdict(list)
    for c in clips:
        r = refs[c.key]
        item = r, predictions[c.key]
        views[c.source].append(item)
        if c.source == "livekit":
            views[r.cohort].append(item)
            pcm[c.sha256].append(item)
    views["livekit_first_per_pcm"] = [g[0] for g in pcm.values()]
    views["livekit_singletons"] = [g[0] for g in pcm.values() if len(g) == 1]
    result = {
        "lock": digest(LOCK),
        "gate_lock": digest(GATE_FILE),
        "controls": digest(CONTROL_FILE),
        "scripts": manifest(
            [
                ROOT / "scripts" / f"reasoning_gap_external_{n}.py"
                for n in ("metric", "score")
            ]
        ),
        "livekit_ids": unique_ids,
        "livekit_duplicates": duplicate_audit(pcm),
        "datasets": {
            key: panel(items, key in ("fdb", "livekit")) for key, items in views.items()
        },
    }
    write_json(RESULT, result)
    print(
        json.dumps(
            {"scored": len(clips), "result": digest(RESULT), "panels": list(views)}
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seal-gate", action="store_true", required=True)
    parser.parse_args()
    seal_gate()
