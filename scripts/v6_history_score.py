import numpy as np

from scripts import v6_listener_score as metrics
from scripts import v6_speaker_history as study
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

RESULT = study.PLAN.with_name("speaker_history_test.json")
SET = study.ANALYSIS
DOMAINS = study.DOMAINS


def gate(compare, penalty):
    rules = SET["gate"]
    baseline, foreign, smaller, *_ = SET["compare"]
    reference = compare[baseline]
    main = reference["equal_domain"]["listener_ce"]
    return {
        "largest_delta": main["delta"] <= rules["largest_delta"],
        "upper_bound": main["ci"][1] < rules["upper_bound"],
        "every_domain_improves": all(reference[d]["listener_ce"]["delta"] < 0 for d in DOMAINS),
        "majority_floor": all(
            reference[d]["majority_accuracy"]["delta"] >= rules["majority_min_delta"]
            for d in DOMAINS
        ),
        "foreign": compare[foreign]["equal_domain"]["listener_ce"]["ci"][1]
        < rules["foreign_advantage_ci_upper"],
        "capacity": compare[smaller]["equal_domain"]["listener_ce"]["ci"][1]
        < rules["capacity_advantage_ci_upper"],
        "stable_repeats": all(penalty[d] <= SET["stress_max_ce_penalty"] for d in DOMAINS),
    }


def measures(x, pop, domain):
    if domain == "italian":
        x = metrics.seven(x)
    s = metrics.depth.measure(x, x, pop.votes, pop.y, pop.majority)
    s.pop("actor_accuracy")
    s["plurality_with_argmax_ties"] = np.where(
        pop.votes.sum(1) > 0, x.argmax(1) == pop.votes.argmax(1), np.nan
    )
    return s


def subsets(x, history):
    n = (history >= 0).sum(-1)
    groups = [n == 0, (n >= 1) & (n <= 4), n > 4]
    result = {}
    for name, which in zip(study.PANEL["length_slices"], groups, strict=True):
        raw = x[which]
        result[name] = {
            "valid": int(np.isfinite(raw).sum()),
            "n": len(raw),
            "ce": float(np.nanmean(raw)) if np.isfinite(raw).any() else None,
        }
    return result


def evaluate(arm, pop, parts):
    by_kind = {k: {} for k in study.METHODS}
    views = {k: {} for k in study.METHODS}
    for d in DOMAINS:
        records = {k: [] for k in study.METHODS}
        for seed in study.SPEC["seeds"]:
            file = study.ROOT / d / (arm + "." + str(seed) + ".npy")
            batch = np.load(file, allow_pickle=False)
            for key, block in zip(study.METHODS, batch, strict=True):
                records[key].append([measures(scores, pop[d], d) for scores in block])
        for key, trials in records.items():
            result = [metrics.average(same_order) for same_order in zip(*trials, strict=True)]
            by_kind[key][d] = metrics.average(result)
            draws = np.stack([item["listener_ce"] for item in result])
            views[key][d] = {
                "position": subsets(draws, parts[d]["self"]),
                "orders": np.nanmean(draws, axis=1).tolist(),
                "seeds": [float(np.nanmean([e["listener_ce"] for e in run])) for run in trials],
            }
    return by_kind, views


def report():
    lock = committed(study.LOCK)
    parts = study.panel(False)
    if lock != study.inventory(parts):
        raise ValueError("History outputs changed")
    pop, _ = metrics.depth.populations()
    rng = np.random.default_rng(SET["seed"])
    draws = {}
    for d, t in parts.items():
        if not np.array_equal(pop[d].actors.astype(str), t["actors"]):
            raise ValueError("History refers to different speakers")
        draws[d] = metrics.Resample(pop[d].actors, rng, SET["repeats"])
    values = {}
    variants = {}
    for arm in study.SPEC["arm"]:
        by_kind, checks = evaluate(arm, pop, parts)
        for k in study.METHODS:
            key = arm + "." + k
            values[key] = by_kind[k]
            variants[key] = checks[k]
    summaries = {k: metrics.summarize(v) for k, v in values.items()}
    main = values[SET["main"]]
    compare = {k: metrics.contrasts(main, values[k], draws) for k in SET["compare"]}
    schedule = {}
    for arm in study.SPEC["arm"]:
        raw = values[arm + ".none"]
        schedule[arm] = {
            kind: metrics.contrasts(values[arm + "." + kind], raw, draws)
            for kind in ("conditional", "unconditional", "repeat")
        }
    target = SET["main"].rsplit(".", 1)[0]
    stress = {d: schedule[target]["repeat"][d]["listener_ce"]["delta"] for d in DOMAINS}
    passed = gate(compare, stress)
    result = {
        "predictions": digest(study.LOCK),
        "means": summaries,
        "details": variants,
        "contrasts": compare,
        "history_changes": schedule,
        "gate": passed,
    }
    write_once(RESULT, result)
    print("same speaker", compare[SET["compare"][0]]["equal_domain"]["listener_ce"])
    print("sustained", stress, passed)


if __name__ == "__main__":
    report()
