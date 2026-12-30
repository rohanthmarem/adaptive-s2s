from __future__ import annotations

import math
import re
from collections import Counter
from itertools import zip_longest

import numpy as np

from scripts import v6_reply_token as rt
from scripts.v6_reply_token import check
from scripts.v6_reply_token_capture import strip_timings
from scripts.v6_translate_metrics import chrf


EPSILON = 1e-6
DRAWS = 10_000
SEED = 83083
MEASURES = ("natural", "uncensored", "post8", "teacher", "swapped", "teacher_swapped")
SUBSETS = ("eligible", "same_emotion", "same_hard_three", "eligible_donors")
STATS = {"changes", "late", "disabled", "reserved", "constant", "outside", "adjusted"}


def proportion(a, n):
    return a / n if n else None


def summary(values):
    if not values:
        return {"n": 0, "mean": None, "median": None, "p95": None}
    a = np.asarray(values, dtype=np.float64)
    check(np.isfinite(a).all(), "invalid_summary")
    return {"n": len(values), "mean": float(a.mean()), "median": float(np.median(a)),
            "p95": float(np.quantile(a, .95))}


def validate_item(item, code):
    check(set(item) == {"ids", "finish", "terminal", "code", "events", "first_s", "total_s", "head_s",
                        "prepare_s"} and item["code"] == code and type(item["code"]) is type(code), "generation")
    ids = rt.lexical(item["ids"], empty=True)
    finish, terminal = item["finish"], item["terminal"]
    if finish == "cap":
        check(terminal is None and len(ids) == rt.GREEDY, "cap")
    else:
        check(finish in ("stop", "reserved") and len(ids) < rt.GREEDY and type(terminal) is int
              and rt.ORDINARY <= terminal < rt.VOCAB and (finish == "stop") == (terminal in rt.STOPS),
              "terminal")
    counts = item["events"]
    check(counts.keys() <= STATS and all(type(n) is int and n >= 0 for n in counts.values())
          and counts.get("changes", 0) <= counts.get("adjusted", 0)
          and sum(n for k, n in counts.items() if k != "changes") == len(ids) + int(terminal is not None),
          "step_coverage")
    check(0 <= item["prepare_s"] <= item["first_s"] <= item["total_s"] < math.inf
          and item["prepare_s"] <= item["head_s"] <= item["total_s"], "generation_clock")


def validate(row, targets, generated, measured):
    check((row is None) == (targets is None) == (generated is None) == (measured is None),
          "artifacts_disagree")
    if row is None:
        return
    heard = generated["heard"]
    check(heard == measured["heard"] and len(heard) == 2 and all(
        len(m) == 3 and all(type(v) is int and 0 <= v < n for v, n in zip(m, (5, 3, 3), strict=True))
        for m in heard), "categories")
    check(len(targets) == 2 and targets[0] != targets[1] and all(
        2 <= len(t) <= rt.TEACHER and t[-1] == rt.STOPS[0] and rt.lexical(t[:-1]) for t in targets),
        "answers")
    codes = [rt.MAP[c[0]] for c in heard]
    n = len(set(codes)) + 1
    check(measured["native_paths"] == 2*n and measured["native_positions"] == n*sum(map(len, targets)),
          "teacher_paths")
    samples, scores = generated["arms"], measured["arms"]
    check(set(samples) == set(scores) == set(rt.ARMS) and len(row["donors"]) == 2, "arms")
    stable = strip_timings(generated)["arms"]
    for arm in rt.ARMS:
        check(len(samples[arm]) == len(scores[arm]) == 2, "member_count")
        for k, (item, likelihoods) in enumerate(zip(samples[arm], scores[arm], strict=True)):
            missing = arm == "donor" and row["donors"][k] is None
            check((item is None) == (likelihoods is None) == missing, "availability")
            if missing:
                continue
            validate_item(item, None if arm == "text" else codes[k])
            check(len(likelihoods) == 2 and all(math.isfinite(v) and v <= 1e-9 for v in likelihoods),
                  "teacher_result")
            if arm in ("p40", "text"):
                check(item["events"].get("disabled") == len(item["ids"]) + int(item["terminal"] is not None),
                      "bypass_events")
        if arm == "text" or arm == "p40" and codes[0] == codes[1] or arm == "hard" and heard[0] == heard[1]:
            check(stable[arm][0] == stable[arm][1] and scores[arm][0] == scores[arm][1], "control_parity")


def margins(values, assignment):
    return [None if row is None else float(row[k] - row[1-k])
            for row, k in zip(values, assignment, strict=True)]


def verdict(delta):
    observed = [v for v in delta if v is not None]
    check(len(delta) == 2 and all(math.isfinite(v) for v in observed), "margin")
    complete = len(observed) == 2
    correct = sum(v > EPSILON for v in observed)
    return {"observed": len(observed), "complete": int(complete), "each": correct, "both": int(correct == 2),
            "ties": sum(abs(v) <= EPSILON for v in observed),
            "assignment": int(complete and sum(observed) > EPSILON),
            "assignment_ties": int(complete and abs(sum(observed)) <= EPSILON)}


def metrics(values, chosen):
    count = len(chosen)
    keys = ("observed", "complete", "each", "both", "ties", "assignment", "assignment_ties")
    totals = {k: sum(values[i][k] for i in chosen) for k in keys}
    return totals | {"pairs": count, "missing_pairs": count - totals["complete"],
                     "each_rate": proportion(totals["each"], 2 * count),
                     "both_rate": proportion(totals["both"], count),
                     "assignment_rate": proportion(totals["assignment"], count)}


def repeats(ids):
    triples = list(zip(ids, ids[1:], ids[2:]))
    return len(triples) - len(set(triples)), len(triples)


def decode(vocab, ids):
    return vocab.decode(ids, skip_special_tokens=False).strip() if ids else ""


def numbers(text):
    return set(re.findall(r"\d+(?:[.,]\d+)*", text))


def text_overlap(output, context):
    reply, prompt = output.casefold().split(), context.casefold().split()
    return bool(reply and any(reply == prompt[i:i+len(reply)] for i in range(len(prompt)-len(reply)+1)))


def distances(left, right):
    return sum(a != b for a, b in zip_longest(left, right))


def evaluate(vocab, arm, rows, references, generated, teacher, assignments):
    values = {k: [] for k in MEASURES}
    timing = {k: [] for k in ("first_s", "total_s", "head_s", "prepare_s")}
    summaries = {k: [] for k in ("logp_own", "logp_other", "logp_margin", "chrf_own", "chrf_other",
                                  "chrf_margin", "tokens")}
    counts = Counter()
    events = Counter()
    comparison = {k: Counter() for k in ("p40", "hard", "soft", "text")}
    for row, targets, gen, likelihoods, assignment in zip(
            rows, references, generated, teacher, assignments, strict=True):
        if row is None:
            counts["excluded"] += 2
            for outcomes in values.values():
                outcomes.append(verdict([None, None]))
            continue
        context = decode(vocab, row["context"])
        refs = [decode(vocab, ids[:-1]) for ids in targets]
        turns = gen["arms"][arm]
        scores = likelihoods["arms"][arm]
        eligible, raw, suffix = [], [], []
        for k, item in enumerate(turns):
            if item is None:
                counts["no_donor"] += 1
                eligible.append(None)
                raw.append(None)
                suffix.append(None)
                continue
            counts["observed"] += 1
            own = assignment[k]
            ids = item["ids"]
            response = decode(vocab, ids)
            natural = bool(response and item["finish"] == "stop")
            counts[item["finish"]] += 1
            counts["empty"] += int(not response)
            counts["nonempty_stop"] += int(natural)
            counts["query_copy"] += int(text_overlap(response, context))
            counts["new_number"] += int(bool(numbers(response) - numbers(context)))
            repeated, triples = repeats(ids)
            counts["excess_triples"] += repeated
            counts["triples"] += triples
            counts["ordinary_tokens"] += len(ids)
            summaries["tokens"].append(len(ids))
            if arm != "text" or k == 0:
                events.update(item["events"])
                for key in timing:
                    timing[key].append(item[key])
                counts["timed_tokens"] += len(ids)
                counts["timed_steps"] += len(ids) + int(item["terminal"] is not None)
            other = 1 - own
            logp = scores[k]
            summaries["logp_own"].append(logp[own])
            summaries["logp_other"].append(logp[other])
            summaries["logp_margin"].append(logp[own] - logp[other])
            similarity = [chrf(response, ref) for ref in refs] if response else None
            raw.append(similarity)
            eligible.append(similarity if natural else None)
            tail = decode(vocab, ids[8:]) if natural else ""
            suffix.append([chrf(tail, ref) for ref in refs] if tail else None)
            if natural:
                summaries["chrf_own"].append(similarity[own])
                summaries["chrf_other"].append(similarity[other])
                summaries["chrf_margin"].append(similarity[own] - similarity[other])
            for control, changed in comparison.items():
                baseline = gen["arms"][control][k]["ids"]
                changed["turns"] += 1
                changed["nonidentical"] += int(ids != baseline)
                changed["different_first"] += int(ids[:1] != baseline[:1])
                changed["changed_positions"] += distances(ids, baseline)
                changed["total_positions"] += max(len(ids), len(baseline))
        values["natural"].append(verdict(margins(eligible, assignment)))
        values["uncensored"].append(verdict(margins(raw, assignment)))
        values["post8"].append(verdict(margins(suffix, assignment)))
        values["teacher"].append(verdict(margins(scores, assignment)))
        values["swapped"].append(verdict(margins(eligible[::-1], assignment)))
        values["teacher_swapped"].append(verdict(margins(scores[::-1], assignment)))
    n = counts["observed"]
    check(n + counts["excluded"] + counts["no_donor"] == len(rows)*2, "denominator")
    seconds = sum(timing["total_s"])
    diagnostics = {
        "turns": 2 * len(rows), "observed": n, "no_donor": counts["no_donor"], "excluded": counts["excluded"],
        "empty": counts["empty"], "reserved": counts["reserved"], "cap": counts["cap"],
        "stop": counts["stop"], "nonempty_stop": counts["nonempty_stop"],
        "stop_rate": proportion(counts["stop"], 2 * len(rows)), "cap_rate": proportion(counts["cap"], 2 * len(rows)),
        "conditional_cap_rate": proportion(counts["cap"], n),
        "query_copy_rate": proportion(counts["query_copy"], n),
        "new_number_rate": proportion(counts["new_number"], n),
        "excess_triples": counts["excess_triples"], "triples": counts["triples"],
        "repeated_trigram_rate": proportion(counts["excess_triples"], counts["triples"]),
        "changes_vs": {k: dict(v) for k, v in comparison.items()},
        "steps": {k: events[k] for k in sorted(STATS)}, "guard_misses": events["outside"],
        "distributions": {k: summary(v) for k, v in summaries.items()},
        "timing": {k: summary(v) for k, v in timing.items()} | {
            "seconds": seconds, "tokens": counts["timed_tokens"], "positions": counts["timed_steps"],
            "ordinary_tokens_per_second": proportion(counts["timed_tokens"], seconds),
            "positions_per_second": proportion(counts["timed_steps"], seconds),
        },
    }
    return values, diagnostics


def paired(left, right, endpoint, draws):
    diff = np.array([x[endpoint] - y[endpoint] for x, y in zip(left, right, strict=True)], np.int8)
    check(len(diff) == draws.shape[1] and np.abs(diff).max() <= 1, "pairing")
    low, high = np.quantile(diff[draws].mean(axis=1), [.025, .975])
    return {"pairs": len(diff), "wins": int((diff > 0).sum()), "losses": int((diff < 0).sum()),
            "ties": int((diff == 0).sum()), "difference": float(diff.mean()), "low": float(low), "high": float(high)}


def preservation(diagnostics):
    result = {}
    for endpoint in ("cap_rate", "repeated_trigram_rate"):
        for control in ("p40", "hard"):
            a, b = diagnostics["full"][endpoint], diagnostics[control][endpoint]
            result[f"{endpoint}_vs_{control}"] = a is not None and b is not None and a - b <= .05 + 1e-12
    return result


def score(vocab, rows, references, generated, teacher, assignments):
    n = len(rows)
    check(n and len(references) == len(generated) == len(teacher) == len(assignments) == n, "score_length")
    strata = {s: [] for s in SUBSETS}
    for i, (row, targets, gen, ll, assignment) in enumerate(zip(
            rows, references, generated, teacher, assignments, strict=True)):
        check(assignment in ([0, 1], [1, 0]) and all(type(v) is int for v in assignment), "assignment")
        validate(row, targets, gen, ll)
        if row is None:
            continue
        strata["eligible"].append(i)
        left, right = gen["heard"]
        if left[0] == right[0]:
            strata["same_emotion"].append(i)
        if left == right:
            strata["same_hard_three"].append(i)
        if None not in row["donors"]:
            strata["eligible_donors"].append(i)
    outcomes, diagnostics, measurements = {}, {}, {}
    for arm in rt.ARMS:
        values, diagnostics[arm] = evaluate(vocab, arm, rows, references, generated, teacher, assignments)
        outcomes[arm] = values
        measurements[arm] = {
            "all": {key: metrics(items, range(n)) for key, items in values.items()},
            "strata": {name: {key: metrics(values[key], mask) for key in MEASURES}
                       for name, mask in strata.items()},
        }
    draws = np.random.default_rng(SEED).integers(n, size=(DRAWS, n))
    contrasts = {}
    for other in (*rt.ARMS[1:], "swap"):
        control = outcomes[other] if other != "swap" else outcomes["full"]
        contrasts[other] = {}
        for key in ("natural", "teacher"):
            baseline = key if other != "swap" else ("swapped" if key == "natural" else "teacher_swapped")
            contrasts[other][key] = {end: paired(outcomes["full"][key], control[baseline], end, draws)
                                     for end in ("both", "assignment")}
    positive = {k: contrasts[k]["natural"]["both"]["low"] > 0 for k in ("hard", "p40", "donor", "soft")}
    safe = preservation(diagnostics)
    passed = all(positive[k] for k in ("hard", "p40", "donor")) and all(safe.values())
    return {
        "scope": "output_side_acoustic_conditioning", "primary": "full_minus_hard_natural_both",
        "controls": "same_dialogue_delivery_swap_no_verified_speaker_identity",
        "exposure": "previously_used_choice_panel_new_generation_task", "units": n,
        "bootstrap": {"draws": DRAWS, "seed": SEED, "interval": "pointwise_paired_component_percentile_95"},
        "diagnostics": diagnostics, "measurements": measurements, "full_minus": contrasts,
        "teacher_native_paths": sum(item["native_paths"] for item in teacher if item is not None),
        "teacher_native_positions": sum(item["native_positions"] for item in teacher if item is not None),
        "strata": {k: len(v) for k, v in strata.items()},
        "positive_lower95": positive, "preservation": safe, "comparison_passed": passed,
        "raw_increment": passed and positive["soft"], "selection": False, "promotion": False,
        "correctness_claim": False, "naturalness_claim": False, "unseen_voice_claim": False,
        "deployment": False,
    }
