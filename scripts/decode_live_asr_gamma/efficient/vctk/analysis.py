from __future__ import annotations

from collections import Counter, defaultdict
from statistics import mean

import numpy as np
from decode_live_asr_metrics import distribution, tokens
from decode_live_asr_panel import signature
from decode_word_note_align import match

from ... import diagnostics
from .. import report
from . import source as s

ARMS = s.SPEC["design"]["arms"]
ANALYSIS = s.SPEC["analysis"]
GATE = s.SPEC["decision"]
INTERVAL_GROUPS = ("all", "brief", "long", "clean", "ulaw8")


def score(record, raw, words):
    if (signature(raw) if raw is not None else None) != record["raw_text_digest"]:
        raise ValueError("Changed raw hypothesis")
    ok = record["status"] == "ok"
    if ok and (raw is None or record["raw_text_digest"] != record["text_digest"]):
        raise ValueError("Changed delivered text")
    heard = tokens(raw) if ok else []
    errors = diagnostics.edits(words, heard)
    counts = {"ref": len(words), "hyp": len(heard), "edits": match(words, heard).distance}
    diagnostics.verify_edits(counts, errors)
    return counts | {"detail": errors}


def paired(targets, batches):
    grouped = {arm: [] for arm in ARMS}
    for batch in batches:
        arm = batch["guard"]["arm"]
        for row, errors in zip(batch["rows"], batch["scores"], strict=True):
            if errors["id"] != row["id"]:
                raise ValueError("Unpaired edit counts")
            diagnostics.verify_edits(errors, errors["detail"])
            grouped[arm].append((row, errors))
    pairs = []
    for target, base, trial in zip(targets, *grouped.values(), strict=True):
        pair = {"target": target}
        for arm, (row, errors) in zip(ARMS, (base, trial), strict=True):
            report.pilot.check_row(row, target)
            if errors["ref"] != target["ref"] or (row["status"] != "ok" and errors["hyp"]):
                raise ValueError("Missing or changed reference")
            pair[arm] = row | {
                "score": errors, "queue": row["peak_pending_samples"] / 16,
                "from_file_end": row["ms"]["ready"] + s.SPEC["channel"]["pad_right_samples"] / 16,
            }
        pairs.append(pair)
    if not pairs or len(pairs) != len({p["target"]["id"] for p in pairs}):
        raise ValueError("Repeated or missing trial")
    return pairs


def groups(pairs):
    subsets = defaultdict(list)
    subsets["all"] = pairs
    for pair in pairs:
        r = pair["target"]
        for key in (r["kind"], r["channel"], f"block{r['block']}", r["kind"] + "_" + r["channel"],
                    "accent_" + r["accent"]):
            subsets[key].append(pair)
    return subsets


def resample(targets, unit, draws):
    strata = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(targets):
        if unit == "speaker":
            assignment = (row["kind"] == "brief") == (row["channel"] == "clean")
            key, cluster = (row["block"], assignment), row["team"]
        elif unit == "recording":
            key, cluster = (row["block"], row["kind"], row["channel"]), row["id"]
        else:
            raise ValueError("Unknown sampling unit")
        strata[key][cluster].append(i)
    rng = np.random.default_rng(ANALYSIS["seed"])
    samples = []
    for key, clusters in sorted(strata.items()):
        indices = np.asarray([clusters[k] for k in sorted(clusters)])
        picks = rng.integers(len(indices), size=(draws, len(indices)))
        samples.append(indices[picks].reshape(draws, -1))
    return np.concatenate(samples, axis=1)


def intervals(pairs, unit, draws=None):
    indices = resample([p["target"] for p in pairs], unit, draws or ANALYSIS["draws"])

    def arrays(key):
        return [np.array([key(p[arm]) for p in pairs]) for arm in ARMS]

    cpu = arrays(lambda r: r["ms"]["cpu"])
    wall = arrays(lambda r: r["ms"]["wall"])
    tails = {
        key: arrays(lambda r: r["ms"][key]) for key in ("ready", "backlog", "slowest_push", "wait", "callback")
    }
    tails["queue"] = arrays(lambda r: r["queue"])
    errors = arrays(lambda r: r["score"]["edits"])
    words = np.array([p["target"]["ref"] for p in pairs])
    estimates = defaultdict(list)
    for begin in range(0, len(indices), 256):
        chosen = indices[begin:begin + 256]
        for key, (a, b) in (("cpu", cpu), ("wall", wall)):
            estimates[key + "_ratio"].append(b[chosen].sum(1) / a[chosen].sum(1))
        for key, (a, b) in tails.items():
            change = np.percentile(b[chosen], [50, 95], axis=1) - np.percentile(a[chosen], [50, 95], axis=1)
            estimates[key + "_p50_ms"].append(change[0])
            estimates[key + "_p95_ms"].append(change[1])
        numerators = [v[chosen].sum(1) for v in errors]
        den = words[chosen].sum(1)
        estimates["wer_delta"].append((numerators[1] - numerators[0]) / den)
        for arm, num in zip(ARMS, numerators, strict=True):
            estimates[arm + "_wer"].append(num / den)
    return {
        key: np.percentile(np.concatenate(values), [2.5, 97.5]).tolist()
        for key, values in estimates.items()
    }


def summarize(rows):
    terms = Counter()
    for row in rows:
        terms.update({k: row["score"][k] for k in ("ref", "hyp", "edits")})
        terms.update(row["score"]["detail"])
    durations = {key: distribution([r["ms"][key] for r in rows]) for key in report.pilot.METRICS}
    for key in ("queue", "from_file_end"):
        durations[key] = distribution([r[key] for r in rows])
    audio = sum(r["samples"] for r in rows)
    return {
        "n": len(rows), "samples": audio, "scheduled_frames": sum((r["samples"] + 511) // 512 for r in rows),
        "accepted": sum(r["accepted"] for r in rows), "consumed": sum(r["consumed"] for r in rows),
        "frames": sum(r["frames"] for r in rows), "ms": durations, "counts": dict(terms),
        "wer": terms["edits"] / terms["ref"], "word_exact": sum(r["score"]["edits"] == 0 for r in rows),
        "seconds_cpu_per_audio_s": durations["cpu"]["total"] / (audio / 16),
        "status": dict(Counter(r["status"] for r in rows)),
        "failed": [r["id"] for r in rows if r["status"] != "ok"],
        "timeouts": sum(r["status"] == "timeout" for r in rows),
        "stalls": sum(r["stalls"] for r in rows), "stalled": sum(r["stalls"] > 0 for r in rows),
        "callback_overruns": sum(r["ms"]["callback"] > 32 for r in rows),
        "late_deliveries": sum(r["ms"]["delivery_lag"] > 32 for r in rows),
    }


def changes(pairs):
    stock, trial = ARMS
    result = {}
    for key in (*report.pilot.METRICS, "queue"):
        def measure(row):
            return row["queue"] if key == "queue" else row["ms"][key]

        delta = [measure(p[trial]) - measure(p[stock]) for p in pairs]
        result[key] = distribution(delta) | {
            "regressions": sum(x > 0 for x in delta),
            "worst_id": pairs[delta.index(max(delta))]["target"]["id"],
            "best_id": pairs[delta.index(min(delta))]["target"]["id"],
        }
    return result


def comparison(pairs, uncertainty):
    rows = {arm: [p[arm] for p in pairs] for arm in ARMS}
    systems = {arm: summarize(items) for arm, items in rows.items()}
    stock, trial = systems.values()
    diffs = {
        k: [p["target"]["id"] for p in pairs if p["stock"][k] != p["park4"][k]]
        for k in ("status", "raw_text_digest", "text_digest", "output_digest", "score")
    }
    return {
        "speakers": len({p["target"]["team"] for p in pairs}), "systems": systems,
        "differences": diffs, "paired_ms": changes(pairs),
        "ratios": {
            k: trial["ms"][k]["total"] / stock["ms"][k]["total"] for k in ("cpu", "wall")
        },
        "delta_ms": {
            key: {stat: r[stat] - stock["ms"][key][stat] for stat in ("median", "p95", "max", "total")}
            for key, r in trial["ms"].items()
        },
        "intervals": {unit: intervals(pairs, unit) for unit in ("speaker", "recording")} if uncertainty else {},
    }


def workers(batches):
    result = {}
    for arm in ARMS:
        runs = [b for b in batches if b["guard"]["arm"] == arm]
        result[arm] = {
            "startup": [r["startup"] for r in runs],
            "status": [r["warmup"] for r in runs],
            "start_ms": mean(r["startup"]["ready_ms"] for r in runs),
            "cpu_s": sum(r["process_cpu_ms"] for r in runs) / 1000,
            "reaped_cpu_s": sum(r["guard"]["reaped_cpu_s"] for r in runs),
            "wall_s": sum(r["guard"]["elapsed_s"] for r in runs),
            "peak_mib": max(report.peak_mib(r["guard"], r["peak"]) for r in runs),
            "worker_peak_mib": max(r["peak"] for r in runs) / 2**20,
        }
    return result


def decision(summary, costs):
    all_turns = summary["all"]
    stock, trial = [costs[k] for k in ARMS]
    full = all_turns["systems"]
    intervals_95 = all_turns["intervals"]["speaker"]
    cpu_ratio = all_turns["ratios"]["cpu"]
    parity = not any(all_turns["differences"].values()) and all(
        r["status"] == {"ok": r["n"]} and r["accepted"] == r["frames"] == r["scheduled_frames"]
        and r["samples"] == r["consumed"] for r in full.values()
    )
    cpu = {
        "all": cpu_ratio <= GATE["max_cpu_ratio"],
        "interval": intervals_95["cpu_ratio"][1] < GATE["max_cpu_ratio_upper95"],
        "workers": trial["reaped_cpu_s"] / stock["reaped_cpu_s"] <= GATE["max_reaped_cpu_ratio"],
        **{key: summary[key]["ratios"]["cpu"] <= GATE["max_block_cpu_ratio"] for key in ("block0", "block1")},
    }
    safety = {
        "startup": trial["start_ms"] - stock["start_ms"] <= GATE["max_mean_startup_ms_delta"],
        "rss": trial["peak_mib"] - stock["peak_mib"] <= GATE["max_peak_mib_delta"],
        "callback": all(r["callback_overruns"] <= GATE["max_callback_overruns"] for r in full.values()),
        "delivery": all(r["late_deliveries"] <= GATE["max_late_delivery_turns"] for r in full.values()),
    }
    for key in ("brief", "long"):
        group = summary[key]
        delta = group["delta_ms"]
        base, alt = [group["systems"][a] for a in ARMS]
        cpu[key] = group["ratios"]["cpu"] <= GATE["max_kind_cpu_ratio"]
        safety[key + "_stalls"] = alt["stalls"] - base["stalls"] <= GATE["max_kind_extra_stalls"]
        safety[key + "_p50_endpoint"] = delta["ready"]["median"] <= GATE["max_kind_p50_endpoint_delta_ms"]
        for metric in ("ready", "backlog", "queue", "wait", "slowest_push"):
            name = "endpoint" if metric == "ready" else metric
            safety[f"{key}_p95_{name}"] = delta[metric]["p95"] <= GATE[f"max_kind_p95_{name}_delta_ms"]
    wall = {
        "paced": all_turns["ratios"]["wall"] < 1, "workers": trial["wall_s"] < stock["wall_s"],
        "interval": intervals_95["wall_ratio"][1] < 1,
    }
    return {
        "parity": parity, "cpu": cpu, "safety": safety, "wall": wall,
        "joint": parity and all(cpu.values()) and all(safety.values()) and all(wall.values()),
    }


def analyze(targets, batches):
    pairs = paired(targets, batches)
    sections = {key: comparison(items, key in INTERVAL_GROUPS) for key, items in groups(pairs).items()}
    costs = workers(batches)
    return {"workers": costs, "subsets": sections, "decision": decision(sections, costs)}
