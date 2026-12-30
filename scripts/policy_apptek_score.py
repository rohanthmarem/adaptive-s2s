from __future__ import annotations

from collections import Counter

import numpy as np

from scripts import policy_apptek_data as data
from scripts import policy_apptek_model as model


OUTCOMES = ("agent", "self", "quiet", "tie", "censored")


def dyad_means(values, groups, n):
    totals = np.bincount(groups, weights=values, minlength=n)
    counts = np.bincount(groups, minlength=n)
    return np.divide(totals, counts, out=np.full(n, np.nan), where=counts > 0)


def mean(values):
    valid = np.isfinite(values)
    return float(values[valid].mean()) if valid.any() else None


def interval(values, draws):
    valid = np.isfinite(values)
    mass = draws[:, valid].sum(axis=1)
    active = mass > 0
    count = int(active.sum())
    lo = hi = None
    if count >= 3900:
        samples = (draws[:, valid] @ values[valid])[active] / mass[active]
        lo, hi = map(float, np.quantile(samples, [.025, .975]))
    return {"mean": mean(values), "lower": lo, "upper": hi, "valid": count, "dyads": int(valid.sum())}


def metrics(outcomes, groups, n, y, p):
    decide = p >= 2 / 3
    false = decide & ~y
    miss = (~decide) & y
    q = np.clip(p, 1e-12, 1 - 1e-12)
    costs = dyad_means(2 * false + miss, groups, n)
    briers = dyad_means((p - y) ** 2, groups, n)
    result = {
        "turns": int(decide.sum()), "waits": int((~decide).sum()),
        "true_starts": int((decide & y).sum()), "correct_waits": int((~decide & ~y).sum()),
        "false_starts": int(false.sum()), "missed_starts": int(miss.sum()),
        "self_alarms": int((false & (outcomes == "self")).sum()),
        "quiet_alarms": int((false & (outcomes == "quiet")).sum()),
        "brier": mean(briers), "cost": mean(costs),
        "accuracy": mean(dyad_means(decide == y, groups, n)),
        "log_loss": mean(dyad_means(-np.where(y, np.log(q), np.log1p(-q)), groups, n)),
    }
    return result, briers, costs


def matched(items, pairs, groups, y, ok, forecasts, draws):
    n = draws.shape[1]
    scored = [(a, b) for a, b in pairs if ok[a] and ok[b]]
    left = np.asarray([a for a, _ in scored], dtype=np.int64)
    right = np.asarray([b for _, b in scored], dtype=np.int64)
    g = groups[left]
    different = y[left] != y[right]
    result = {"potential": len(pairs), "pairs": len(scored), "dyads": len(set(g)),
              "discordant": int(different.sum()), "discordant_dyads": len(set(g[different])),
              "unresolved": len(pairs) - len(scored), "arms": {}}
    errors, ranks = {}, {}
    for arm, p in forecasts.items():
        error = (p - y) ** 2
        pair = .5 * (error[left] + error[right])
        errors[arm] = dyad_means(pair, g, n)
        delta = np.where(y[left], 1., -1.) * (p[left] - p[right])
        ranks[arm] = dyad_means((.5 + .5 * np.sign(delta[different])), g[different], n)
        strict = ((p[left] >= 2 / 3) == y[left]) & ((p[right] >= 2 / 3) == y[right])
        result["arms"][arm] = {
            "brier": mean(errors[arm]), "concordance": mean(ranks[arm]),
            "both_correct": int(strict.sum()), "both_correct_discordant": int(strict[different].sum()),
            "rank_ties": int((delta[different] == 0).sum()),
        }
    for name in ("cheap", "swap"):
        result[name] = interval(errors[name] - errors["full"], draws)
        result[name + "_rank"] = interval(ranks["full"] - ranks[name], draws)
    result["full_vs_swap_actions_changed"] = int(sum(
        (forecasts["full"][i] >= 2 / 3) != (forecasts["swap"][i] >= 2 / 3) for pair in scored for i in pair))
    return result


def grade(items, packet, outcomes, check):
    data.require(len(items) == len(outcomes) and all(x in OUTCOMES for x in outcomes), "reference_coverage")
    data.require(packet == model.packet(items, packet["arms"]), "changed_prediction_binding")
    index = {g: i for i, g in enumerate(sorted({q.dyad for q in items}))}
    n = len(index)
    groups = np.asarray([index[q.dyad] for q in items], dtype=np.int64)
    rng = np.random.default_rng(98017)
    draws = rng.multinomial(n, np.full(n, 1 / n), size=4096)
    names = np.asarray(outcomes)
    ok = np.isin(names, ["self", "quiet", "agent"])
    y = names == "agent"
    by_arm = {k: np.asarray(p, dtype=np.float64) for k, p in packet["arms"].items()}
    arms, briers, costs = {}, {}, {}
    for name, p in by_arm.items():
        check()
        arms[name], briers[name], costs[name] = metrics(names[ok], groups[ok], n, y[ok], p[ok])
    effects = {a: interval(briers[a] - briers["full"], draws) for a in arms if a != "full"}
    utility = {a: interval(costs[a] - costs["full"], draws) for a in arms if a != "full"}
    pairs = packet["pairs"]
    comparisons = {}
    for name, subset in (
        ("matched", pairs),
        ("same_recording", [(a, b) for a, b in pairs if items[a].issue == items[b].issue]),
        ("within_80ms", [(a, b) for a, b in pairs if abs(items[a].duration - items[b].duration) <= 80]),
    ):
        check()
        comparisons[name] = matched(items, subset, groups, y, ok, by_arm, draws)
    paired = comparisons["matched"]
    support = {
        "scored": int(ok.sum()), "dyads": len(set(groups[ok])),
        "per_class": int(min(y[ok].sum(), (~y[ok]).sum())),
        **{k: paired[k] for k in ("pairs", "discordant", "discordant_dyads")},
    }
    failed = [k for k, m in data.SUPPORT.items() if support[k] < m]
    checks = [effects[k] for k in data.SCORE["controls"]] + [paired[k] for k in ("cheap", "swap")]
    if failed:
        status = "insufficient_support"
    elif (all(c["lower"] is not None and c["lower"] > 0 for c in checks)
          and paired["arms"]["full"]["concordance"] > .5 and arms["full"]["cost"] < arms["cheap"]["cost"]
          and arms["full"]["false_starts"] < arms["cheap"]["false_starts"]):
        status = "meets_registered_checks"
    else:
        status = "criteria_not_met"
    return {
        "offered": len(items), "scored": support["scored"], "outcomes": dict(Counter(outcomes)),
        "unresolved": int((~ok).sum()), "support": support, "insufficient": failed, "status": status,
        "all_dyads": n, "calls": len({x.issue for x in items}), "arms": arms,
        "brier_gain": effects, "cost_gain": utility, **comparisons,
    }
