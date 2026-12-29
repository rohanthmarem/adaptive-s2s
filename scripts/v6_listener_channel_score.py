import argparse
from pathlib import Path

import numpy as np
import torch

from scripts import v6_deep_voice_score as previous
from scripts import v6_listener_channel as fit
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

base = previous.base
ref = base.ref
PLAN = fit.PLAN
PRIMARY = PLAN["primary"]
RULE = PLAN["metrics"]


def conditions():
    return [f"{arm}.{history}" for arm in fit.ARMS for history in fit.CFG["names"]] + RULE[
        "references"
    ]


def comparisons():
    return [
        k
        for k in conditions()
        if k != PRIMARY and (k.startswith("marginal.") or k.endswith(".self"))
    ]


def require(panel):
    names = conditions()
    if (
        len(names) != len(set(names))
        or set(panel) != set(names)
        or any(set(x) != set(fit.DOMAINS) for x in panel.values())
    ):
        raise ValueError("Incomplete listener comparisons")


def supported(rows):
    if set(rows) != {*fit.DOMAINS, "equal_domain"}:
        raise ValueError("Missing channel comparison domain")
    for trial in rows.values():
        for metric in ("majority_accuracy", "listener_ce"):
            v = trial[metric]
            lower, upper = v["ci"]
            if (
                v["valid"] != RULE["repeats"]
                or not np.isfinite([v["delta"], lower, upper]).all()
                or not lower <= v["delta"] <= upper
            ):
                raise ValueError("Invalid speaker interval")
    return rows["equal_domain"]["listener_ce"]["ci"][1] < RULE["upper_listener_ce_ci_below"]


def gates(rows):
    if (
        set(rows) != set(comparisons())
        or PRIMARY != "marginal.self"
        or RULE["repeats"] != ref.PLAN["repeats"]
        or RULE["confirmed"]
        or RULE["promote"]
    ):
        raise ValueError("Changed observed listener criteria")
    evidence = {k: bool(supported(v)) for k, v in rows.items()}
    reference = rows[RULE["versus"]]
    wins = sum(int(reference[d]["listener_ce"]["delta"] < 0) for d in fit.DOMAINS)
    material = bool(reference["equal_domain"]["listener_ce"]["delta"] <= -RULE["material"])
    accurate = bool(
        reference["equal_domain"]["majority_accuracy"]["delta"] >= -RULE["max_majority_drop"]
    )
    return {
        "passed": material
        and accurate
        and wins >= RULE["minimum_domain_wins"]
        and all(evidence[k] for k in RULE["strict"]),
        "wins": wins,
        "material": material,
        "majority": accurate,
        "supported": evidence,
        "confirmed": False,
        "promote": False,
    }


def controls(parts, record):
    parent = committed(previous.pool.PRED)
    if (
        record["baseline"] != fit.sha(previous.pool.PRED)
        or record["trajectory"] != parent["trajectory"]
    ):
        raise ValueError("Different prior listener predictions")
    for name, domain, values in previous.methods(parts, parent):
        if name in RULE["references"]:
            yield name, domain, values


def methods(parts, record):
    for arm in fit.ARMS:
        for domain in fit.DOMAINS:
            z = base.load(fit.path_for(arm, domain), record["arrays"][arm][domain])
            for name, values in zip(fit.CFG["names"], z.swapaxes(0, 1), strict=True):
                yield f"{arm}.{name}", domain, values
    yield from controls(parts, record)


def evaluate(by_method, checks, samples, original):
    require(by_method)
    require(checks)
    scores = {key: ref.metrics.summarize(values) for key, values in by_method.items()}
    for name in RULE["references"]:
        if scores[name] != original["scores"][name] or checks[name] != original["stress"][name]:
            raise ValueError(f"Prior listener result changed for {name}")
    primary = by_method[PRIMARY]
    contrasts = {
        key: ref.metrics.contrasts(primary, by_method[key], samples) for key in comparisons()
    }
    return {"gate": gates(contrasts), "scores": scores, "stress": checks, "contrasts": contrasts}


def score():
    fit.design()
    record = committed(fit.PRED)
    parts = fit.prior.src.prior.panel(False)
    if fit.predictions(parts) != record:
        raise ValueError("Failed label-free replay")
    prior = committed(previous.pool.OUT)
    if prior["packet"] != fit.sha(previous.pool.PRED) or prior["reader"] != fit.sha(
        Path("scripts/v6_deep_voice_score.py")
    ):
        raise ValueError("Unverified prior listener result")
    pops, _ = ref.metrics.depth.populations()
    rng = np.random.default_rng(ref.PLAN["seed"])
    samples = {}
    for d in fit.DOMAINS:
        if not np.array_equal(pops[d].actors.astype(str), parts[d]["actors"]):
            raise ValueError("Listener and speaker rows do not match")
        samples[d] = ref.metrics.Resample(pops[d].actors, rng, ref.PLAN["repeats"])
    panels = {"single": {}, "ensemble": {}}
    audits = {mode: {} for mode in panels}
    for k, d, values in methods(parts, record):
        if d in panels["single"].get(k, {}):
            raise ValueError("Two predictions for the same comparison")
        result = base.earlier.reduce_both(d, pops[d], parts[d]["self"], values)
        for mode, (points, checks) in result.items():
            panels[mode].setdefault(k, {})[d] = points
            audits[mode].setdefault(k, {})[d] = checks
    results = {
        mode: evaluate(points, audits[mode], samples, prior[mode])
        for mode, points in panels.items()
    }
    return results | {
        "primary": PRIMARY,
        "exploratory": True,
        "plan": fit.sha(fit.SPEC),
        "reader": fit.sha(Path("scripts/v6_listener_channel_score.py")),
        "packet": fit.sha(fit.PRED),
        "prior": fit.sha(previous.pool.OUT),
        "support": record["trajectory"],
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    result = score()
    if args.verify:
        if committed(fit.OUT) != result:
            raise ValueError("Listener result changed")
    else:
        write_once(fit.OUT, result)
    print(result["single"]["gate"], digest(fit.OUT), flush=True)
