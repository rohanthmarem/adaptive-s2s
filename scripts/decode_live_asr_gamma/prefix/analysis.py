from __future__ import annotations

import math
from collections import Counter, defaultdict

from ..cadence import analysis
from ..cadence.schedule import PACKET
from ..cadence_paired.report import accounting
from ..empty.analysis import distribution
from .plan import SPEC
from .telemetry import CLOCKS, ERRORS, MODES


def passes(capture, native=False):
    return [
        (
            x["stopping"], x["samples"], x["output"], x["lines"], x["updated"],
            [(e["final"], e["token_count"], e["tokens"]) for e in x["events"]] if native else None,
        )
        for x in capture["updates"]
    ]


def identical(a, b, native=False):
    for left, right in zip(a, b, strict=True):
        if any(left[k] != right[k] for k in (
            "id", "silero", "calls", "cache", "counts", "positions", "text_sha256", "timing_sha256", "unfinished",
        )):
            return False
        for key in ("endpoints", "abandoned"):
            if len(left[key]) != len(right[key]):
                return False
            for u, v in zip(left[key], right[key], strict=True):
                if any(u.get(k) != v.get(k) for k in (
                    "capture_first", "first", "stop", "last_voice", "output", "fallback", "repeat", "partial_digest",
                )):
                    return False
                if any(u["trace"][k] != v["trace"][k] for k in ("received", "consumed", "status", "draining")):
                    return False
                if not u["complete_trace"] or not v["complete_trace"] or passes(u, native) != passes(v, native):
                    return False
    return True


def share(replay, total):
    return replay / total if total else None


def event_stats(events, worker_ms):
    verified = [e for e in events if e["draft"]]
    diverged = [e for e in verified if e["mismatches"]]
    compared = [e for e in diverged if e["compared"]]
    out = {}
    for key in ("wall", "cpu"):
        totals = {
            clock: sum(e[clock][key] for e in events) / 1e6
            for clock in CLOCKS
        }
        out[key] = {
            "ms": totals,
            "replay_each_ms": distribution(e["replay"][key] / 1e6 for e in diverged if e["replayed"]),
            "crop_each_ms": distribution(e["replay"][key] / 1e6 for e in diverged if e["cropped"]),
            "replay_over_decode": share(totals["replay"], totals["decode"]),
            "replay_over_decode_excluding_shadow": share(
                totals["replay"], totals["decode"] - totals["shadow_copy"] - totals["shadow_compare"]
            ),
            "replay_over_worker": share(totals["replay"], worker_ms[key]),
        }
    return {
        "segments": len(events), "decoded": sum(e["decoded"] for e in events),
        "full": sum(e["full"] for e in events), "verified": len(verified),
        "diverged": len(diverged), "all_accepted": len(verified) - len(diverged),
        "draft_tokens": sum(e["draft"] for e in verified), "accepted": sum(e["accepted"] for e in verified),
        "mismatches": sum(len(e["mismatches"]) for e in verified),
        "replay_calls": sum(bool(e["replayed"]) for e in events),
        "replay_rows": sum(e["replayed"] for e in events), "crop_rows": sum(e["cropped"] for e in events),
        "identified": sum(e["identified"] for e in verified),
        "resets": sum(e["reset"] for e in events), "native_finals": sum(e["final"] for e in events),
        "appends": sum(e["emitted"] > 0 for e in events), "invalidations": sum(e["invalidated"] for e in events),
        "stale": sum(e["stale"] for e in events), "bad_shapes": sum(e["bad_shape"] for e in events),
        "unsupported": sum(e["unsupported"] for e in events),
        "decoder_errors": sum(e["decode_errors"] for e in events),
        "compared": len(compared),
        "exact": {
            key: sum(e[key + "_exact"] for e in compared) for key in ("key", "value", "prediction", "logits")
        },
        "max_abs": {k: max((e[k] for e in compared), default=None) for k in ERRORS},
        **out,
    }


def trace(rows, worker_ms, arm):
    groups = defaultdict(list)
    bad = empty = updates = incomplete = 0
    draft_positions = []
    for row in rows:
        for category in ("endpoints", "abandoned"):
            for capture in row[category]:
                last = None
                bad += not capture["complete_trace"]
                for update in capture["updates"]:
                    phase = "stop" if update["stopping"] else "partial"
                    updates += 1
                    empty += not update["events"]
                    incomplete += update["updated"] != len(update["events"])
                    for e in update["events"]:
                        groups["all"].append(e)
                        groups[phase].append(e)
                        groups[category].append(e)
                        changed = bool(e["emitted"] or e["reset"])
                        unsafe = (
                            e["stale"] or e["unsupported"] or e["bad_shape"] or e["decode_errors"]
                            or (changed and not e["invalidated"]) or e["frames"] != e["before"] + e["emitted"]
                            or (e["reset"] and e["before"]) or bool(e["token_count"]) != bool(e["decoded"])
                            or (e["decoded"] and not min(e["decode"].values()))
                            or (e["draft"] and not (e["full"] and e["identified"] and e["verification"]["wall"]))
                            or (e["decoded"] and e["frames"] == 0)
                        )
                        if last is None:
                            unsafe |= bool(e["before"])
                        else:
                            unsafe |= not e["reset"] and e["before"] != last["frames"]
                            unsafe |= e["epoch"] != last["epoch"] + int(e["reset"]) + int(bool(e["emitted"]))
                        if e["mismatches"]:
                            n = e["accepted"] + 1
                            unsafe |= e["replayed"] != (0 if arm == "compact" else n)
                            unsafe |= e["cropped"] != (n if arm == "compact" else 0)
                            unsafe |= bool(e["compared"]) != (arm == "shadow")
                            unsafe |= not e["replay"]["wall"]
                            unsafe |= not e["replay"]["cpu"] and arm != "compact"
                            unsafe |= any(e[k] < 0 for k in ERRORS)
                        else:
                            unsafe |= bool(e["replayed"] or e["cropped"] or e["compared"])
                        bad += bool(unsafe)
                        last = e
                        if e["draft"]:
                            draft_positions.append({
                                "phase": phase, "abandoned": category == "abandoned",
                                **{k: e[k] for k in ("draft", "accepted", "mismatches", "replayed", "cropped")},
                            })
    return {
        "by_phase": {k: event_stats(groups[k], worker_ms) for k in ("all", "stop", "partial", "endpoints", "abandoned")},
        "updates": updates, "no_new_segments": empty, "segment_count_mismatches": incomplete,
        "unsafe": bad + incomplete, "drafts": draft_positions,
    }


def ceiling(turns):
    base, stop, optimistic = [], [], []
    for t in turns:
        ms = t["ms"]["endpoint"]
        parts = [(x["stopping"], e["replay"]["wall"] / 1e6) for x in t["updates"] for e in x["events"]]
        base.append(ms)
        stop.append(max(0, ms - sum(cost for final, cost in parts if final)))
        optimistic.append(max(0, ms - sum(cost for _, cost in parts)))
    full = distribution(base)
    result = {"endpoints": len(turns), "observed": full}
    for key, data in (("stop_only", stop), ("optimistic", optimistic)):
        lower = distribution(data)
        result[key] = {
            "ms": lower, "affected": sum(x != y for x, y in zip(base, data, strict=True)),
            "gain_ms": {q: full[q] - lower[q] for q in ("p50", "p95", "max")} if data else None,
        }
    return result


def noise(a, b):
    x, y = (distribution(t["ms"]["endpoint"] for t in turns) for turns in (a, b))
    return abs(x["p95"] - y["p95"]) if x and y else None


def sufficient(baseline, gain, noise_ms):
    return bool(baseline and noise_ms is not None and gain >= 15 and gain >= 0.1 * baseline and gain > noise_ms)


def gate(identities, report, bound, noise_ms):
    events = report["by_phase"]["all"]
    n = events["diverged"]
    gain = bound["optimistic"]["gain_ms"]
    return {
        "identity": all(identities),
        "diverged": n > 0,
        "complete_safe": (
            not report["unsafe"] and events["identified"] == events["verified"]
            and n == events["replay_calls"] == events["compared"]
        ),
        "key_bytes": events["exact"]["key"] == n,
        "value_bytes": events["exact"]["value"] == n,
        "next_token": events["exact"]["prediction"] == n,
        "ceiling": bool(gain and sufficient(bound["observed"]["p95"], gain["p95"], noise_ms)),
    }


def groups(refs, batches):
    output = defaultdict(list)
    for batch in batches:
        expected = [r for r in refs if batch["block"] < 0 or batch["block"] == r["block"]]
        for ref, row in zip(expected, batch["primary"], strict=True):
            if (
                any(ref[k] != row[k] for k in ("id", "kind", "samples", "pcm"))
                or row["counts"]["ref"] != len(ref["words"]) or row["cpu"] <= 0
                or any(len(row[k]) * PACKET != ref["samples"] for k in ("callback", "blocking", "arrival"))
                or row["calls"] != sum(t["fallback"] for t in row["endpoints"])
                or row["cache"] or any(not math.isfinite(row[k]) for k in ("cpu", "wall"))
            ):
                raise ValueError("Input, output or callback accounting changed")
            output[batch["arm"]].append(row)
    for data in output.values():
        if [r["id"] for r in data] != [r["id"] for r in refs]:
            raise ValueError("Unpaired or incomplete input order")
    return dict(output)


def quality(summary):
    return (
        not any(summary[k] for k in ("corruption", "errors", "timeouts", "unretired", "invalid"))
        and summary["frames"] == SPEC["design"]["frames"] and summary["counts"]["ref"] == SPEC["design"]["words"]
        and summary["windows"] == SPEC["design"]["windows"]
    )


def changes(a, b, native=False):
    deltas = analysis.paired(a, b)
    return {
        "identical": identical(a, b, native),
        "absolute_p95_gap_ms": noise(analysis.endpoints(a), analysis.endpoints(b)),
        "passes_changed": sum(
            [
                passes(t, native) for k in ("endpoints", "abandoned") for t in u[k]
            ] != [
                passes(t, native) for k in ("endpoints", "abandoned") for t in v[k]
            ]
            for u, v in zip(a, b, strict=True)
        ),
        **deltas,
    }


def comparison(stage, refs, batches, logs, prior_noise=None):
    from .run import schedule

    expected = schedule(stage)
    if (
        [(b["block"], b["arm"]) for b in batches] != expected
        or [log["arm"] for log in logs] != [arm for _, arm in expected]
    ):
        raise ValueError("Changed worker order")
    data = groups(refs, batches)
    summary = {arm: analysis.summary(rows) for arm, rows in data.items()}
    reports = {}
    cpu = Counter()
    wall = Counter()
    for log in logs:
        cpu[log["arm"]] += log["cpu_s"] * 1000
        wall[log["arm"]] += log["wall_s"] * 1000
    for arm, rows in data.items():
        if arm in MODES:
            reports[arm] = trace(rows, {"wall": wall[arm], "cpu": cpu[arm]}, arm)
    clean = all(quality(x) for x in summary.values())
    result = {
        "summaries": summary, "accounting": {arm: accounting(rows) for arm, rows in data.items()},
        "valid_outputs": clean, "trace": reports,
        "workers": [{k: v for k, v in b.items() if k != "primary"} for b in batches],
    }
    if stage == "pilot":
        a, shadow, b = (data[k] for k in ("wheel_a", "shadow", "wheel_b"))
        aa, first, second = changes(a, b), changes(a, shadow), changes(b, shadow)
        bound = ceiling(analysis.endpoints(shadow))
        checks = gate(
            [clean, aa["identical"], first["identical"], second["identical"]],
            reports["shadow"], bound, aa["absolute_p95_gap_ms"],
        )
        return result | {
            "aa": aa, "wheel_a_vs_shadow": first, "wheel_b_vs_shadow": second,
            "ceiling": bound, "checks": checks, "eligible": all(checks.values()),
        }
    a, b = data["native"], data["compact"]
    match = changes(a, b, native=True)
    left, right = (summary[k]["ms"] for k in ("native", "compact"))
    x, y = left["endpoint"], right["endpoint"]
    checks = {
        "clean": clean, "identity": match["identical"],
        "no_unsafe_events": not any(r["unsafe"] for r in reports.values()),
        "verified_crop": reports["compact"]["by_phase"]["all"]["crop_rows"] > 0,
        "p95": bool(x and y and sufficient(x["p95"], x["p95"] - y["p95"], prior_noise)),
        "p50": bool(x and y and y["p50"] <= x["p50"]),
        "work_cpu": right["cpu"]["total"] <= left["cpu"]["total"],
        "worker_cpu": cpu["compact"] <= cpu["native"],
    }
    return result | {
        "paired": match, "checks": checks, "criteria_met": all(checks.values()),
        "by_length": {
            kind: {arm: analysis.summary([r for r in rows if r["kind"] == kind]) for arm, rows in data.items()}
            for kind in sorted({r["kind"] for r in refs})
        },
    }
