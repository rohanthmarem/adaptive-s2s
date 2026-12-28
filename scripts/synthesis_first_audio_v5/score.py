from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from itertools import product
from math import ceil, floor

from .clock import ARMS, RATE, REGIONS, Estimate, callback_grid, region
from .protocol import CELLS, PROXIES, RESULT, SCOPE, SEAL, SPEC, encode, fingerprint, rows, sealed, write

RULE = SPEC["readout"]
PLAN = SPEC["labeler"]


def ratio(a, b):
    return round(a / b, 7) if b else None


def interval(cells, p, lower, upper, slack):
    for edge in cells:
        if edge["reason"] != "supported":
            continue
        earliest = max(edge["start"] + 1, edge["earliest"] - slack)
        latest = min(edge["end"], edge["latest"] + slack)
        if p < earliest:
            upper = min(upper, edge["index"])
        if p >= latest:
            lower = max(lower, edge["index"] + 1)
    if lower > upper:
        raise ValueError("Conflicting acoustic intervals")
    return lower, upper


def count_cut(base, bounds, credits):
    lo, hi = bounds
    informative = bounds != base
    counts = Counter(callbacks=1, informative=int(informative), unresolved=int(lo != hi),
                     single_supported=int(informative and lo == hi), structural=int(base[0] == base[1]),
                     disputes=int(credits["v4"] != credits["estimate"]))
    for name in ARMS:
        value = credits[name]
        if not base[0] <= value <= base[1]:
            raise ValueError("Impossible structural credit")
        counts[name + "_early"] = int(value > hi)
        counts[name + "_late"] = int(value < lo)
        counts[name + "_outside"] = int(value < lo or value > hi)
        counts[name + "_excess"] = max(0, lo - value, value - hi)
    return counts


def summary(total):
    meta = (
        "renders", "timed", "fallback", "word_slots", "internal", "supported", "supported_in_time",
        "callbacks", "informative", "structural", "single_supported", "unresolved", "disputes",
        "touching", "touching_supported",
        "prefixes", "stable_prefixes",
    )
    state = {name: total[name] for name in meta}
    state["supported_fraction"] = ratio(total["supported"], total["internal"])
    state["informative_fraction"] = ratio(total["informative"], total["callbacks"])
    state["arms"] = {}
    for arm in ARMS:
        result = {k: total[arm + "_" + k] for k in ("early", "late", "outside", "excess")}
        result["rate"] = ratio(result["outside"], total["informative"])
        result["all_callback_minimum"] = ratio(result["outside"], total["callbacks"])
        state["arms"][arm] = result
    return state


def prefix_counts(row, observation):
    info = observation["prefix"]
    count = info["stable_words"]
    counts = Counter(prefixes=1, stable_prefixes=int(count is not None), empty_prefixes=int(count == 0))
    for arm in ARMS:
        guess = row["prefix_credits"][arm]
        counts[arm + "_lcp_distance"] += abs(guess - info["lcp"])
        if count is not None:
            counts[arm + "_prefix_higher"] += guess > count
            counts[arm + "_prefix_lower"] += guess < count
            counts[arm + "_prefix_distance"] += abs(guess - count)
    return counts


def prefix_summary(counts):
    n = counts["stable_prefixes"]
    data = dict(prefixes=counts["prefixes"], stable=n, stable_empty=counts["empty_prefixes"],
                unresolved=counts["prefixes"] - n, arms={})
    for arm in ARMS:
        data["arms"][arm] = dict(
            higher=counts[arm + "_prefix_higher"], lower=counts[arm + "_prefix_lower"],
            mean_distance_stable=ratio(counts[arm + "_prefix_distance"], n),
            mean_distance_lcp=ratio(counts[arm + "_lcp_distance"], counts["prefixes"]),
        )
    return data


def quantile(values, pct):
    if not values:
        return None
    index = (len(values) - 1) * pct / 100
    low, high = floor(index), ceil(index)
    return round(values[low] + (values[high] - values[low]) * (index - low), 7)


def contrasts(clusters):
    config = RULE["bootstrap"]
    rng = random.Random(config["seed"])
    names = RULE["primary_contrasts"]
    records = [
        (c["informative"], *(c["estimate_outside"] - c[k + "_outside"] for k in names))
        for c in clusters
    ]
    replicates = [[] for _ in names]
    for _ in range(config["repetitions"]):
        draws = rng.choices(records, k=len(records))
        n, *diffs = (sum(values) for values in zip(*draws, strict=True))
        if n:
            for collection, diff in zip(replicates, diffs, strict=True):
                collection.append(diff / n)
    total, *differences = (sum(col) for col in zip(*records, strict=True))
    results = {}
    for name, diff, data in zip(names, differences, replicates, strict=True):
        data.sort()
        results[name] = dict(
            n_sentences=len(records), paired_difference=ratio(diff, total),
            valid_replicates=len(data), interval95=[quantile(data, p) for p in config["percentiles"]],
        )
    return results


def domains(row):
    return ("all", "voice/" + row["voice"], "suite/" + row["suite"], "speed/" + str(row["speed"]))


def regions(voice, place):
    return ("region/" + place, "voice_region/" + voice + "/" + place)


def members():
    return [
        "all", *("voice/" + x for x in SCOPE["voices"]), *("region/" + x for x in REGIONS),
        *("voice_region/" + v + "/" + r for v, r in product(SCOPE["voices"], REGIONS)),
        *("suite/" + x for x in SCOPE["suites"]), *("speed/" + str(x) for x in SCOPE["rotating_speeds"]),
    ]


def evaluate(pairs, ms):
    slack = RATE * ms // 1000
    totals = {name: Counter() for name in members()}
    clusters = defaultdict(Counter)
    support, status = Counter(), Counter()
    prefixes = {mode: Counter() for mode in ("all", "dispute", "control")}
    cases = []
    for row, obs in pairs:
        trial = Estimate.restore(row)
        if (obs["id"] != row["id"] or obs["pair"] != row["pair"] or obs["prefix_samples"] != row["prefix"]
                or obs["pcm_sha256"] != row["pcm_sha256"] or len(obs["cells"]) != len(trial.text.split())):
            raise ValueError("Mismatched synthetic observation")
        timed = trial.status == "timed"
        status[trial.status] += 1
        per_region = {name: Counter() for name in REGIONS}
        base = Counter(renders=1, timed=int(timed), fallback=int(not timed))
        for edge in obs["cells"]:
            reason = edge["reason"]
            support[reason] += 1
            cell = per_region[region(2 * edge["index"] + 1, 2 * len(obs["cells"]))]
            cell["word_slots"] += 1
            cell["internal"] += reason not in ("call_final", "unknown_calls")
            if edge["index"] in row["touching"]:
                cell["touching"] += 1
                cell["touching_supported"] += reason == "supported"
            if reason == "supported":
                cell["supported"] += 1
                center = (edge["earliest"] + edge["latest"]) // 2
                per_region[region(center, trial.samples)]["supported_in_time"] += 1
        for p in callback_grid(trial.samples):
            call_bounds = trial.bounds(p)
            bounds = interval(obs["cells"], p, *call_bounds, slack)
            counts = count_cut(call_bounds, bounds, trial.credits(p))
            per_region[region(p, trial.samples)].update(counts)
        short = prefix_counts(row, obs)
        per_region[region(row["prefix"], trial.samples)].update(short)
        prefixes["all"].update(short)
        prefixes["dispute" if row["dispute"] else "control"].update(short)
        joint = base.copy()
        for place, part in per_region.items():
            joint.update(part)
            for label in regions(row["voice"], place):
                if part["callbacks"]:
                    totals[label].update(base)
                totals[label].update(part)
        for label in domains(row):
            totals[label].update(joint)
        clusters[row["sentence"]].update(joint)
        cases.append(dict(pair=row["pair"], slack_ms=ms, **summary(joint)))
    if len(clusters) != SCOPE["sentences"] or any(c["renders"] != len(SCOPE["voices"]) for c in clusters.values()):
        raise ValueError("Incomplete voice clusters")
    summaries = {name: summary(totals[name]) for name in members()}
    return dict(
        slack_ms=ms, totals=summaries["all"], contrasts=contrasts(list(clusters.values())),
        boundary_status=dict(support), prediction_status=dict(status),
        prefixes={k: prefix_summary(c) for k, c in prefixes.items()},
    ), summaries, cases


def evidence(primary, summaries):
    arms = primary["totals"]["arms"]
    voice_cells = [summaries["voice/" + voice] for voice in SCOPE["voices"]]
    return dict(
        bounded_both=all(row["interval95"][1] is not None and row["interval95"][1] < 0
                         for row in primary["contrasts"].values()),
        early_not_worse=arms["estimate"]["early"] <= arms["v4"]["early"],
        late_not_worse=arms["estimate"]["late"] <= arms["v4"]["late"],
        both_voices=all(r["informative"] > 0 and r["arms"]["estimate"]["outside"] <= r["arms"]["v4"]["outside"]
                        for r in voice_cells),
        supported_cells=all(row["supported_in_time"] > 0 and row["informative"] > 0
                            for name, row in summaries.items() if name.startswith("voice_region/")),
    )


def run():
    lock = fingerprint(SEAL)
    pairs = list(zip(sealed(), rows(PROXIES), strict=True))
    if len(pairs) != SCOPE["renders"] or any(obs["seal"] != lock for _, obs in pairs):
        raise ValueError("Incomplete or stale evidence")
    primary, summaries, cases = evaluate(pairs, PLAN["primary_slack_ms"])
    with CELLS.open("xb") as stream:
        for label, row in summaries.items():
            stream.write(encode(dict(cell=label, **row)))
        for trial in cases:
            stream.write(encode(trial))
    checks = evidence(primary, summaries)
    result = dict(
        study=SPEC["study"], primary=primary, checks=checks, further_study=all(checks.values()),
        sensitivity=[evaluate(pairs, ms)[0] for ms in PLAN["sensitivity_slack_ms"]],
        predictions=json.loads(SEAL.read_bytes())["predictions"], seal=lock,
        observations=fingerprint(PROXIES), cells=fingerprint(CELLS),
        verified_endpoints=0, human_word_accuracy=None, listener_recognition=None,
        installed_fourier_pcm_equivalence=None, promotion=False,
    )
    write(RESULT, result)
    print(json.dumps(dict(primary=primary, checks=checks, cells={
        k: [row["supported_in_time"], row["informative"], row["callbacks"]]
        for k, row in summaries.items() if k.startswith("voice_region/")
    })), flush=True)


if __name__ == "__main__":
    run()
