import argparse
from pathlib import Path

import numpy as np
import torch

from scripts import v6_innovation_listener_score as prior
from scripts import v6_speaker_views as fit
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

pool = fit.pool
study = pool.study
bank = pool.bank
ref = study.ref
PLAN = pool.PLAN


def gates(rows):
    rule = PLAN["claims"]
    expected = rule["lower_95_vs"] + rule["challenge_comparisons"]
    if set(rows) != set(expected) or set(expected) != set(PLAN["comparators"]):
        raise ValueError("Missing comparison")
    for conditions in rows.values():
        if set(conditions) != {*bank.DOMAINS, "equal_domain"}:
            raise ValueError("Missing evaluation domain")
        for domain in conditions.values():
            metric = domain["listener_ce"]
            lo, hi = metric["ci"]
            if (
                not np.isfinite([lo, metric["delta"], hi]).all()
                or not lo <= metric["delta"] <= hi
                or metric["valid"] != ref.PLAN["repeats"]
            ):
                raise ValueError("Incomplete speaker comparison")
    mean = {k: v["equal_domain"]["listener_ce"] for k, v in rows.items()}
    supported = {k: r["ci"][1] < 0 for k, r in mean.items()}
    material = {k: mean[k]["delta"] <= -rule["material_gain"] for k in rule["material_gain_vs"]}
    wins = {
        k: sum(rows[k][d]["listener_ce"]["delta"] < 0 for d in bank.DOMAINS)
        for k in rule["wins_vs_small"]
    }
    incremental = mean["wide_delta.self"]["delta"] <= -rule["min_gain_vs_wide_delta"]
    return {
        "passed": all(supported[k] for k in rule["lower_95_vs"])
        and all(material.values())
        and incremental
        and min(wins.values()) >= rule["wins_required"],
        "material": material,
        "incremental": incremental,
        "wins": wins,
        "supported": supported,
        "depth": supported["top.self"] and supported["dual.self"],
        "width": supported["continued.self"],
        "history": supported["wide.foreign"] and supported["wide.empty"],
    }


def reduce_both(domain, pop, history, z):
    if (
        z.shape != (len(fit.SEEDS), *history.shape[:2], 8)
        or z.dtype != np.float32
        or not np.isfinite(z).all()
    ):
        raise ValueError("Malformed calibrated predictions")
    return {
        "single": ref.reduce_predictions(domain, pop, history, z),
        "ensemble": ref.reduce_predictions(
            domain, pop, history, z.mean(0, keepdims=True, dtype=np.float64)
        ),
    }


def controls(parts, primary):
    original = committed(ref.PRED)
    changes = committed(pool.previous.PRED)
    adapted = committed(bank.PRED)
    if (
        ref.predictions(parts) != original
        or pool.previous.predictions(parts) != changes
        or study.predictions(parts) != adapted
        or not primary["trajectory"]
        == original["trajectory"]
        == changes["trajectory"]
        == adapted["trajectory"]
    ):
        raise ValueError("Different histories or control inputs")
    entries = {
        "guided_medium232": (original, ref.path_for),
        "wide_delta": (changes, pool.previous.scores_path),
        "continued_delta": (changes, pool.previous.scores_path),
        "adapted_fused": (adapted, study.scores_path),
    }
    index = ref.CONDITIONS.index("self")
    for arm, (receipt, locate) in entries.items():
        for domain in bank.DOMAINS:
            h = parts[domain]["self"]
            z = prior.read(locate(arm, domain), receipt["arrays"][arm][domain], h)
            yield arm + ".self", domain, z[:, index]


def methods(parts, primary):
    for domain in bank.DOMAINS:
        for arm in PLAN["views"]:
            path = fit.path_for(arm, domain)
            row = primary["arrays"][arm][domain]
            if row["sha"] != digest(path):
                raise ValueError("Changed prediction file")
            with np.load(path, allow_pickle=False) as archive:
                z = archive["logits"]
            if list(z.shape) != row["shape"]:
                raise ValueError("Unexpected score geometry")
            for name, values in zip(fit.CFG["names"], z.swapaxes(0, 1), strict=True):
                yield arm + "." + name, domain, values
    yield from controls(parts, primary)


def evaluate(raw, stress, bootstrap):
    primary = raw[PLAN["primary"] + ".self"]
    rows = {key: ref.metrics.contrasts(primary, raw[key], bootstrap) for key in PLAN["comparators"]}
    return {
        "scores": {key: ref.metrics.summarize(v) for key, v in raw.items()},
        "stress": stress,
        "contrasts": rows,
        "gate": gates(rows),
    }


def score():
    parts = fit.src.prior.panel(False)
    record = committed(pool.PRED)
    if fit.predictions(parts) != record:
        raise ValueError("Replayed listener predictions differ")
    pops, _ = ref.metrics.depth.populations()
    for domain in bank.DOMAINS:
        if not np.array_equal(pops[domain].actors.astype(str), parts[domain]["actors"]):
            raise ValueError("Inconsistent test actor ordering")
    rng = np.random.default_rng(ref.PLAN["seed"])
    bootstrap = {
        d: ref.metrics.Resample(pops[d].actors, rng, ref.PLAN["repeats"]) for d in bank.DOMAINS
    }
    raw = {"single": {}, "ensemble": {}}
    stress = {k: {} for k in raw}
    for key, d, values in methods(parts, record):
        reductions = reduce_both(d, pops[d], parts[d]["self"], values)
        for kind, (outcomes, checks) in reductions.items():
            raw[kind].setdefault(key, {})[d] = outcomes
            stress[kind].setdefault(key, {})[d] = checks
    result = {k: evaluate(raw[k], stress[k], bootstrap) for k in raw}
    for path, names in (
        (bank.OUT, ("guided_medium232", "wide_delta", "adapted_fused")),
        (pool.previous.OUT, ("continued_delta",)),
    ):
        original = committed(path)
        for name in names:
            key = name + ".self"
            for field in ("scores", "stress"):
                if result["single"][field][key] != original[field][key]:
                    raise ValueError("Historical control score changed")
    return result | {
        "plan": pool.sha(pool.SPEC),
        "exploratory": True,
        "primary": PLAN["primary"] + ".self",
        "packet": pool.sha(pool.PRED),
        "reader": pool.sha(Path(__file__)),
        "prior": [pool.sha(p) for p in (bank.OUT, pool.previous.OUT, ref.OUT)],
        "support": record["trajectory"],
    }


def main(verify):
    report = score()
    if verify:
        if committed(pool.OUT) != report:
            raise ValueError("Different listener scores")
    else:
        write_once(pool.OUT, report)
    print(report["single"]["gate"], digest(pool.OUT), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--verify", action="store_true")
    torch.set_num_threads(1)
    main(cli.parse_args().verify)
