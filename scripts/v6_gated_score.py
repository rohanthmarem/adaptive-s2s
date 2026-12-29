import argparse
from pathlib import Path

import numpy as np
import torch

from scripts import v6_gated_views as fit
from scripts import v6_speaker_views_score as earlier
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

pool = fit.pool
ref = earlier.ref
PLAN = pool.PLAN


def conditions():
    return [arm + "." + mode for arm in fit.ARMS for mode in fit.CFG["names"]] + PLAN["prior"]


def comparisons():
    return [
        k
        for k in conditions()
        if k != PLAN["primary"] and (k.startswith("gated.") or k.endswith(".self"))
    ]


def require(panels):
    if (
        len(conditions()) != len(set(conditions()))
        or set(panels) != set(conditions())
        or any(set(x) != set(fit.DOMAINS) for x in panels.values())
    ):
        raise ValueError("Missing method, history control, or domain")


def gates(rows):
    rule = PLAN["gates"]
    if (
        set(rows) != set(comparisons())
        or PLAN["primary"] != "gated.self"
        or rule["causal_scale_claim"]
    ):
        raise ValueError("Wrong WavLM comparison")
    supported = {}
    for key, entry in rows.items():
        if set(entry) != {*fit.DOMAINS, "equal_domain"}:
            raise ValueError("Missing domain")
        for values in entry.values():
            m = values["listener_ce"]
            lo, hi = m["ci"]
            if (
                m["valid"] != ref.PLAN["repeats"]
                or not np.isfinite([lo, hi, m["delta"]]).all()
                or not lo <= m["delta"] <= hi
            ):
                raise ValueError("Invalid listener interval")
        supported[key] = entry["equal_domain"]["listener_ce"]["ci"][1] < 0
    target = rows[rule["vs"]]
    wins = sum(target[d]["listener_ce"]["delta"] < 0 for d in fit.DOMAINS)
    material = target["equal_domain"]["listener_ce"]["delta"] <= -rule["material"]
    return {
        "passed": material
        and wins >= rule["win_domains_min"]
        and all(supported[k] for k in rule["positive_lower"]),
        "depth": all(supported[k] for k in rule["depth_claim"]),
        "adaptation": all(supported[k] for k in rule["adaptation_claim"]),
        "causal_scale": False,
        "wins": wins,
        "material": material,
        "supported": supported,
    }


def load(path, record):
    if digest(path) != record["sha"]:
        raise ValueError("Changed model predictions")
    with np.load(path, allow_pickle=False) as packet:
        if packet.files != ["logits"]:
            raise ValueError("Wrong prediction payload")
        z = packet["logits"]
    if (
        list(z.shape) != record["shape"]
        or z.ndim != 5
        or z.shape[:2] != (len(fit.SEEDS), len(fit.CFG["names"]))
        or z.shape[-1] != 8
        or not z.size
        or z.dtype != np.float32
        or not np.isfinite(z).all()
    ):
        raise ValueError("Invalid speaker prediction matrix")
    return z


def controls(parts, record):
    prior = committed(earlier.pool.PRED)
    if (
        record["baseline"] != pool.sha(earlier.pool.PRED)
        or prior["trajectory"] != record["trajectory"]
    ):
        raise ValueError("Changed baseline test order")
    for key, d, z in earlier.methods(parts, prior):
        if key in PLAN["prior"]:
            yield key, d, z


def methods(parts, record):
    for domain in fit.DOMAINS:
        for arm in fit.ARMS:
            z = load(fit.path_for(arm, domain), record["arrays"][arm][domain])
            for mode, values in zip(fit.CFG["names"], z.swapaxes(0, 1), strict=True):
                yield arm + "." + mode, domain, values
    yield from controls(parts, record)


def evaluate(raw, stress, bootstrap):
    require(raw)
    require(stress)
    primary = raw[PLAN["primary"]]
    rows = {key: ref.metrics.contrasts(primary, raw[key], bootstrap) for key in comparisons()}
    return {
        "gate": gates(rows),
        "scores": {key: ref.metrics.summarize(v) for key, v in raw.items()},
        "stress": stress,
        "contrasts": rows,
    }


def score():
    fit.design()
    record = committed(pool.PRED)
    parts = fit.prior.src.prior.panel(False)
    if fit.predictions(parts) != record:
        raise ValueError("Held predictions changed")
    pops, _ = ref.metrics.depth.populations()
    rng = np.random.default_rng(ref.PLAN["seed"])
    bootstrap = {}
    for domain in fit.DOMAINS:
        if not np.array_equal(pops[domain].actors.astype(str), parts[domain]["actors"]):
            raise ValueError("Different speaker order")
        bootstrap[domain] = ref.metrics.Resample(pops[domain].actors, rng, ref.PLAN["repeats"])
    raw = {"single": {}, "ensemble": {}}
    stress = {k: {} for k in raw}
    for key, domain, values in methods(parts, record):
        if domain in raw["single"].get(key, {}):
            raise ValueError("Duplicate comparison")
        reductions = earlier.reduce_both(domain, pops[domain], parts[domain]["self"], values)
        for mode, (outcomes, checks) in reductions.items():
            raw[mode].setdefault(key, {})[domain] = outcomes
            stress[mode].setdefault(key, {})[domain] = checks
    results = {mode: evaluate(raw[mode], stress[mode], bootstrap) for mode in raw}
    old = committed(earlier.pool.OUT)
    for mode in raw:
        for key in PLAN["prior"]:
            for field in ("scores", "stress"):
                if results[mode][field][key] != old[mode][field][key]:
                    raise ValueError("Prior baseline outcomes changed")
    return results | {
        "primary": PLAN["primary"],
        "exploratory": True,
        "plan": pool.sha(pool.SPEC),
        "reader": pool.sha(Path("scripts/v6_gated_score.py")),
        "packet": pool.sha(pool.PRED),
        "prior": pool.sha(earlier.pool.OUT),
        "support": record["trajectory"],
    }


def main(verify):
    report = score()
    if verify:
        if committed(pool.OUT) != report:
            raise ValueError("Inconsistent listener replay")
    else:
        write_once(pool.OUT, report)
    print(report["single"]["gate"], digest(pool.OUT), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--verify", action="store_true")
    torch.set_num_threads(1)
    main(cli.parse_args().verify)
