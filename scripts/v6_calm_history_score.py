from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from adaptive_s2s import calm_history as history
from adaptive_s2s import calm_specialist as specialist
from scripts import v6_calm_specialist_score as old
from scripts import v6_gated_morgan_score as morgan
from scripts import v6_gated_score as study
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

PLAN = study.pool.SPEC.with_name("calm_history_plan.json")
RESULT = PLAN.with_name("calm_history_test.json")
GENERAL = "gated"
AUX = "guided_medium232"
PRIMARY = "excess"
PREVIOUS = (GENERAL, AUX)
REF = study.ref


def transfer():
    data = morgan.data
    legacy = morgan.legacy
    source = morgan.study
    master = committed(source.RESULT)
    if (
        master["predictions"] != digest(source.PRED)
        or master["reference"] != digest(data.RESULT)
        or committed(data.RESULT)["predictions"] != digest(data.PRED)
        or tuple(study.fit.CFG["names"]) != legacy.CONTROLS
    ):
        raise ValueError("Changed Morgan references")
    table = data.inventory()
    schedule = data.schedule(table)
    entries = [data.identify(v) for v in table.values()]
    data.balanced(entries)
    actors, cue, y, _ = np.asarray(entries).T
    if data.identity(table) != committed(data.MANIFEST)["inputs"] or not np.array_equal(
        actors, schedule["actors"]
    ):
        raise ValueError("Different Morgan order")

    def read(owner, path, name):
        record = committed(path)
        row = owner.read(name, record["inputs"], record["arrays"][name])
        morgan.prior.audit(row, schedule)
        return row[:, legacy.CONTROLS.index("self")]

    scores = {}
    counts = {}
    outcomes = {}
    panels = history.methods(
        read(source, source.PRED, GENERAL),
        read(legacy, data.PRED, AUX),
        actors,
        schedule["self"],
        schedule["foreign"],
    )
    for name, z in panels:
        scores[name] = morgan.prior.summary(z, actors, cue, y, schedule["rounds"])
        counts[name] = morgan.unrestricted(z, y)
        outcomes[name] = morgan.prior.metrics(z, y)
        if name in PREVIOUS and (
            scores[name] != master["models"][name]["self"]
            or counts[name] != master["all_eight"][name]["self"]
        ):
            raise ValueError("Earlier Morgan results changed")
    main = outcomes.pop(PRIMARY)
    contrasts = {
        k: {b: morgan.prior.comparison(main[b], v[b], actors) for b in morgan.prior.BANDS}
        for k, v in outcomes.items()
    }
    return {
        "scores": scores,
        "eight": counts,
        "contrasts": contrasts,
        "clips": len(y),
        "actors": len(np.unique(actors)),
    }


def listening(cfg):
    parts = study.fit.prior.src.prior.panel(False)
    large = committed(study.pool.PRED)
    small = committed(REF.PRED)
    baseline = committed(study.pool.OUT)
    if (
        baseline["packet"] != digest(study.pool.PRED)
        or baseline["support"] != large["trajectory"]
        or large["trajectory"] != small["trajectory"]
        or any(small[k] != v for k, v in REF.inputs(parts).items())
        or list(study.fit.SEEDS) != list(REF.fit.CFG["seeds"])
    ):
        raise ValueError("Changed listening cohort, score code or seed order")
    pops, _ = REF.metrics.depth.populations()
    rng = np.random.default_rng(REF.PLAN["seed"])
    samples = {}
    raw = {}
    stress = {}
    neutrals = {}
    for d in study.fit.DOMAINS:
        pop = pops[d]
        if (
            not np.array_equal(pop.actors.astype(str), parts[d]["actors"])
            or len(pop.actors) != cfg["cohorts"]["listener"][d]
        ):
            raise ValueError("Changed listener actors")
        samples[d] = REF.metrics.Resample(pop.actors, rng, REF.PLAN["repeats"])
        own = parts[d]["self"]
        signals = study.load(study.fit.path_for(GENERAL, d), large["arrays"][GENERAL][d])
        prior = study.earlier.prior.read(REF.path_for(AUX, d), small["arrays"][AUX][d], own)
        panels = history.methods(
            signals[:, study.fit.CFG["names"].index("self")],
            prior[:, REF.CONDITIONS.index("self")],
            parts[d]["actors"],
            own,
            parts[d]["foreign"],
        )
        for name, z in panels:
            summaries, checks = REF.reduce_predictions(d, pop, own, z)
            raw.setdefault(name, {})[d] = summaries
            stress.setdefault(name, {})[d] = checks
            neutrals.setdefault(name, {})[d] = old.neutral(z, pop.votes)
    scores = {k: REF.metrics.summarize(v) for k, v in raw.items()}
    for name in PREVIOUS:
        if (
            scores[name] != baseline["single"]["scores"][name + ".self"]
            or stress[name] != baseline["single"]["stress"][name + ".self"]
        ):
            raise ValueError("Earlier speaker scores changed")
    main = raw.pop(PRIMARY)
    return {
        "scores": scores,
        "stress": stress,
        "neutral": neutrals,
        "contrasts": {k: REF.metrics.contrasts(main, v, samples) for k, v in raw.items()},
    }


def gate(cfg, transfer, listener):
    expected = set(history.ARMS) - {PRIMARY}
    if (
        set(transfer["contrasts"]) != expected
        or set(listener["contrasts"]) != expected
        or any(
            set(listener["neutral"][k]) != set(cfg["cohorts"]["listener"])
            for k in (PRIMARY, GENERAL, "family")
        )
    ):
        raise ValueError("Incomplete condition set")
    rules = cfg["gate"]
    effects = transfer["contrasts"]
    change = effects[GENERAL]["open"]
    ce = listener["contrasts"][GENERAL]["equal_domain"]["listener_ce"]
    index = morgan.prior.CLASSES.tolist().index(specialist.CALM)
    calm_delta = (
        transfer["eight"][PRIMARY]["accuracy"][index]
        - transfer["eight"][GENERAL]["accuracy"][index]
    )
    neutral_delta = float(
        np.mean(
            [
                listener["neutral"][PRIMARY][k]["recall"]
                - listener["neutral"][GENERAL][k]["recall"]
                for k in cfg["cohorts"]["listener"]
            ]
        )
    )
    family_delta = float(
        np.mean(
            [
                listener["neutral"][PRIMARY][k]["recall"]
                - listener["neutral"]["family"][k]["recall"]
                for k in cfg["cohorts"]["listener"]
            ]
        )
    )
    checks = {
        "family_neutral": family_delta > 0,
        "gain": change["delta"] >= rules["open_gain"],
        "sign_test": change["exact_p"] <= rules["exact_max"],
        "every_seed": len(change["seed"]) == 3 and all(x > 0 for x in change["seed"]),
        "specialist": effects[AUX]["open"]["delta"] >= rules["minimum_vs_specialist"],
        "restricted": effects[GENERAL]["accuracy"]["delta"] >= rules["restricted_noninferiority"],
        "calm": calm_delta >= rules["calm_min_gain"],
        "listener": ce["ci"][1] <= rules["listener_upper"],
        "neutral": neutral_delta >= rules["neutral_min_delta"],
        "specificity": all(effects[k]["open"]["delta"] > 0 for k in ("constant", "reverse")),
    }
    passed = all(checks.values())
    foreign = effects["foreign"]["open"]
    return {
        "passed": passed,
        "history": passed and foreign["delta"] > 0 and foreign["exact_p"] <= rules["exact_max"],
        "checks": checks,
        "calm": calm_delta,
        "neutral": neutral_delta,
        "neutral_over_family": family_delta,
    }


def score():
    cfg = committed(PLAN)
    if (
        cfg["generalist"] != GENERAL
        or cfg["specialist"] != AUX
        or cfg["primary"] != PRIMARY
        or cfg["condition"] != "self"
        or cfg["labels"] != list(morgan.legacy.AFFECT_LABELS)
        or cfg["arms"] != list(history.ARMS)
        or any(study.pool.sha(Path(p)) != sha for p, sha in cfg["pins"].items())
    ):
        raise ValueError("Unsupported protocol")
    first = transfer()
    second = listening(cfg)
    prior = committed(old.RESULT)
    for name in (*PREVIOUS, "family", "balanced"):
        for key, panel, fields in (
            ("morgan", first, ["scores", "eight"]),
            ("listener", second, ["scores", "neutral", "stress"]),
        ):
            if any(panel[field][name] != prior[key][field][name] for field in fields):
                raise ValueError("Changed reference measurements")
    return {
        "plan": digest(PLAN),
        "model": study.pool.sha(Path(history.__file__).resolve().relative_to(Path.cwd().resolve())),
        "reader": study.pool.sha(Path("scripts/v6_calm_history_score.py")),
        "primary": PRIMARY,
        "morgan": first,
        "listener": second,
        "gate": gate(cfg, first, second),
        "exploratory": True,
        "promote": False,
    }


def main(verify):
    result = score()
    if verify:
        if committed(RESULT) != result:
            raise ValueError("Specialist replay differs")
    else:
        write_once(RESULT, result)
    print(result["gate"], digest(RESULT))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    torch.set_num_threads(1)
    main(parser.parse_args().verify)
