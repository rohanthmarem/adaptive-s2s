from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from scripts import v6_crosswave_reader as fit
from scripts import v6_polyglot_score as earlier
from scripts.v6_cache import digest
from scripts.v6_polyglot_mix import supported
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed

RULE = fit.PLAN["metrics"]
DOMAINS = tuple(RULE["domains"])
REFERENCE = fit.CONFIG["baselines"]
PRIMARY = fit.CONFIG["primary"]
OUT = fit.PRED.with_name("crosswave_test.json")


def conditions():
    keys = (
        [f"{arm}.{mode}" for arm in fit.ARMS for mode in fit.NAMES]
        + [fit.SHIFT]
        + REFERENCE
    )
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate comparison")
    return keys


def comparisons():
    return [
        key
        for key in conditions()
        if key != PRIMARY and (key.startswith("cross.") or key.endswith(".self"))
    ]


def gates(rows, depth, repeats):
    if set(rows) != set(comparisons()):
        raise ValueError("Missing comparison")
    evidence = {key: supported(row, DOMAINS, repeats) for key, row in rows.items()}
    direct = supported(depth, DOMAINS, repeats)
    rule = RULE["pass"]
    target = rows[rule["margin_against"]]
    equal = target["equal_domain"]
    wins = sum(int(target[d]["listener_ce"]["delta"] < 0) for d in DOMAINS)
    material = bool(equal["listener_ce"]["delta"] <= -rule["ce_improvement_at_least"])
    majority = bool(
        equal["majority_accuracy"]["delta"] >= rule["majority_delta_vs_late_at_least"]
    )
    passed = (
        material
        and majority
        and wins >= rule["positive_domains_vs_late"]
        and all(evidence[k] for k in rule["ce_upper_bound_below_zero_vs"])
    )
    claims = RULE["attribution_requires_negative_ce_upper"]
    attribution = {}
    for claim, (source, *targets) in claims.items():
        if source == PRIMARY:
            attribution[claim] = all(evidence[key] for key in targets)
        elif source == "depth18.self" and targets == ["depth15.self"]:
            attribution[claim] = direct
        else:
            raise ValueError("Unknown listener contrast")
    return {
        "passed": passed,
        "wins": wins,
        "material": material,
        "majority": majority,
        "supported": evidence,
        "attribution": attribution,
    }


def evaluate(points, checks, samples, original, metrics, repeats):
    keys = conditions()
    for panel in (points, checks):
        if set(panel) != set(keys) or any(
            set(d) != set(DOMAINS) for d in panel.values()
        ):
            raise ValueError("Incomplete matched wave assessment")
    scores = {key: metrics.summarize(points[key]) for key in keys}
    if any(
        original["scores"][k] != scores[k] or original["stress"][k] != checks[k]
        for k in REFERENCE
    ):
        raise ValueError("Different prior listener estimates")
    rows = {
        key: metrics.contrasts(points[PRIMARY], points[key], samples)
        for key in comparisons()
    }
    depth = metrics.contrasts(points["depth18.self"], points["depth15.self"], samples)
    return {
        "gate": gates(rows, depth, repeats),
        "scores": scores,
        "stress": checks,
        "contrasts": rows,
        "depth18_minus_depth15": depth,
    }


def read_shift(path, entry):
    if path.is_symlink() or digest(path) != entry["sha"]:
        raise ValueError("Changed within-speaker control")
    with np.load(path, allow_pickle=False) as packet:
        if packet.files != ["logits"]:
            raise ValueError("Unexpected fields in control")
        values = packet["logits"]
    if (
        list(values.shape) != entry["shape"]
        or values.ndim != 4
        or values.shape[0] != len(fit.CONFIG["seeds"])
        or values.shape[-1] != 8
        or not values.size
        or values.dtype != np.float32
        or not np.isfinite(values).all()
    ):
        raise ValueError("Unusable within-speaker control")
    return values


def methods(parts, record, old, deep):
    for arm in fit.ARMS:
        for d in DOMAINS:
            array = deep.base.load(fit.path_for(arm, d), record["arrays"][arm][d])
            for key, values in zip(fit.NAMES, array.swapaxes(0, 1), strict=True):
                yield f"{arm}.{key}", d, values
    for d in DOMAINS:
        yield (
            fit.SHIFT,
            d,
            read_shift(fit.path_for(fit.SHIFT, d), record["arrays"][fit.SHIFT][d]),
        )
    for key, d, values in deep.methods(parts, old):
        if key in REFERENCE:
            yield key, d, values


def validate_earlier(record, deep):
    old = committed(deep.pool.PRED)
    prior = committed(deep.pool.OUT)
    wf = committed(deep.base.pool.PRED)
    wf_prior = committed(deep.base.pool.OUT)
    for path in (deep.pool.OUT, deep.base.pool.OUT, deep.base.pool.PRED):
        if sha(path) != fit.PLAN["pins"][path.name]:
            raise ValueError("Unregistered baseline comparison")
    earlier.check_baseline(
        record,
        wf,
        wf_prior,
        sha(Path("scripts/v6_gated_score.py")),
        sha(deep.base.pool.PRED),
    )
    if (
        old["baseline"] != record["baseline"]
        or old["trajectory"] != record["trajectory"]
        or prior["packet"] != sha(deep.pool.PRED)
        or prior["reader"] != sha(Path("scripts/v6_deep_voice_score.py"))
        or prior["support"] != record["trajectory"]
        or prior["prior"] != sha(deep.base.pool.OUT)
    ):
        raise ValueError("Different baseline panel")
    return old, prior


def score():
    from scripts import v6_deep_voice_score as deep
    from scripts.v6_polyglot_parity import native_cpu

    native_cpu()
    base = deep.base
    record = committed(fit.PRED)
    parts = base.fit.prior.src.prior.panel(False)
    if fit.predictions(base.fit, parts) != record:
        raise ValueError("Failed label-free replay")
    old, prior = validate_earlier(record, deep)
    ref = base.ref
    populations, _ = ref.metrics.depth.populations()
    earlier.check_support(populations, parts, DOMAINS, RULE | {"domains": len(DOMAINS)})
    rng = np.random.default_rng(ref.PLAN["seed"])
    repeats = ref.PLAN["repeats"]
    if tuple(base.fit.DOMAINS) != DOMAINS:
        raise ValueError("Changed bootstrap order")
    samples = {
        d: ref.metrics.Resample(populations[d].actors, rng, repeats) for d in DOMAINS
    }
    panels = {"single": {}, "ensemble": {}}
    audits = {mode: {} for mode in panels}
    for key, d, values in methods(parts, record, old, deep):
        if d in panels["single"].get(key, {}):
            raise ValueError("Duplicate wave estimates")
        results = base.earlier.reduce_both(d, populations[d], parts[d]["self"], values)
        for mode, (points, checks) in results.items():
            panels[mode].setdefault(key, {})[d] = points
            audits[mode].setdefault(key, {})[d] = checks
    return {
        mode: evaluate(points, audits[mode], samples, prior[mode], ref.metrics, repeats)
        for mode, points in panels.items()
    } | {
        "primary": PRIMARY,
        "exploratory": True,
        "plan": sha(fit.bank.SPEC),
        "reader": sha(Path("scripts/v6_crosswave_score.py")),
        "packet": sha(fit.PRED),
        "prior": sha(deep.pool.OUT),
        "support": record["trajectory"],
        "singletons": {d: record["sources"][d]["singletons"] for d in DOMAINS},
    }


if __name__ == "__main__":
    from scripts.v6_nv_hold import write_once

    cli = argparse.ArgumentParser()
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    report = score()
    if args.verify:
        if committed(OUT) != report:
            raise ValueError("Changed wave evidence")
    else:
        write_once(OUT, report)
    print(report["single"]["gate"], digest(OUT), flush=True)
