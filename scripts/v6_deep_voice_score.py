import argparse
from pathlib import Path

import numpy as np
import torch

from scripts import v6_deep_voice_reader as fit
from scripts import v6_gated_score as base
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

ref = base.ref
pool = fit.pool
PLAN = pool.PLAN
PRIMARY = PLAN["primary"]


def conditions():
    return [f"{arm}.{history}" for arm in fit.ARMS for history in fit.CFG["names"]] + PLAN["prior"]


def comparisons():
    return [
        k for k in conditions() if k != PRIMARY and (k.startswith("pair.") or k.endswith(".self"))
    ]


def require(panel):
    names = conditions()
    if (
        len(names) != len(set(names))
        or set(panel) != set(names)
        or any(set(d) != set(fit.DOMAINS) for d in panel.values())
    ):
        raise ValueError("Incomplete listener evidence")


def supported(conditions_by_domain):
    if set(conditions_by_domain) != {*fit.DOMAINS, "equal_domain"}:
        raise ValueError("Missing or unexpected corpus")
    for trial in conditions_by_domain.values():
        v = trial["listener_ce"]
        lower, upper = v["ci"]
        if (
            v["valid"] != ref.PLAN["repeats"]
            or not np.isfinite([v["delta"], lower, upper]).all()
            or not lower <= v["delta"] <= upper
        ):
            raise ValueError("Invalid paired listener interval")
    return bool(conditions_by_domain["equal_domain"]["listener_ce"]["ci"][1] < 0)


def gates(rows):
    rule = PLAN["gates"]
    if (
        set(rows) != set(comparisons())
        or PRIMARY != "pair.self"
        or rule["causal_scale_claim"]
        or not rule["apply_claims_after_primary"]
    ):
        raise ValueError("Changed upper layer readout comparisons")
    evidence = {k: supported(v) for k, v in rows.items()}
    baseline = rows[rule["vs"]]
    wins = sum(int(baseline[d]["listener_ce"]["delta"] < 0) for d in fit.DOMAINS)
    material = bool(baseline["equal_domain"]["listener_ce"]["delta"] <= -rule["material"])
    passed = (
        material
        and wins >= rule["win_domains_min"]
        and all(evidence[k] for k in rule["positive_lower"])
    )
    return {
        "passed": passed,
        "material": material,
        "wins": wins,
        "depth": passed and all(evidence[k] for k in rule["depth_claim"]),
        "pairing": passed and all(evidence[k] for k in rule["paired_claim"]),
        "adaptation": passed and all(evidence[k] for k in rule["adaptation_claim"]),
        "causal_scale": False,
        "supported": evidence,
    }


def controls(parts, record):
    prior = committed(base.pool.PRED)
    if (
        record["baseline"] != pool.sha(base.pool.PRED)
        or record["trajectory"] != prior["trajectory"]
    ):
        raise ValueError("Different source recordings")
    for name, domain, values in base.methods(parts, prior):
        if name in PLAN["prior"]:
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
    for name in PLAN["prior"]:
        if scores[name] != original["scores"][name] or checks[name] != original["stress"][name]:
            raise ValueError(f"Prior listener result changed for {name}")
    primary = by_method[PRIMARY]
    contrasts = {
        key: ref.metrics.contrasts(primary, by_method[key], samples) for key in comparisons()
    }
    return {"gate": gates(contrasts), "scores": scores, "stress": checks, "contrasts": contrasts}


def score():
    fit.design()
    record = committed(pool.PRED)
    parts = fit.prior.src.prior.panel(False)
    if fit.predictions(parts) != record:
        raise ValueError("Failed label-free replay")
    prior = committed(base.pool.OUT)
    if prior["packet"] != pool.sha(base.pool.PRED) or prior["reader"] != pool.sha(
        Path("scripts/v6_gated_score.py")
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
        "plan": pool.sha(pool.SPEC),
        "reader": pool.sha(Path("scripts/v6_deep_voice_score.py")),
        "packet": pool.sha(pool.PRED),
        "prior": pool.sha(base.pool.OUT),
        "support": record["trajectory"],
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    result = score()
    if args.verify:
        if committed(pool.OUT) != result:
            raise ValueError("Listener result changed")
    else:
        write_once(pool.OUT, result)
    print(result["single"]["gate"], digest(pool.OUT), flush=True)
