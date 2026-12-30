from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from scripts import v6_contrast_choice as base
from scripts import v6_contrast_choice_run as original
from scripts import v6_fresh_requests as panel
from scripts import v6_fresh_transfer as prior
from scripts import v6_update_choice as update
from scripts import v6_update_choice_run as trained
from scripts.v6_cache import digest
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed, write_once
from scripts.v6_tone_memory_fit import fingerprint

PLAN = prior.PLAN.with_name("update_transfer_plan.json")
SEAL = PLAN.with_name("update_transfer_predictions.json")
SCORE = PLAN.with_name("update_transfer_score.json")
PROTOCOL = "4f1ab80ae7b09607bab2ff3877b985a28055e8f0a0a791482f4dd8e8e5a0ddb4"
FIT = "23fe372a5ca84abc4c0b35c6df4938bf67833d2ab6579141d269e70451b0131f"


def trace(decision):
    scores = decision.scores
    if (
        scores.ndim != 1
        or not len(scores)
        or not np.isfinite(scores).all()
        or decision.logits.shape != (2,)
        or decision.logits.dtype != np.float64
        or not np.isfinite(decision.logits).all()
    ):
        raise ValueError("Invalid sentence or action margins")
    best = scores.max()
    tied = int(np.count_nonzero(scores == best) > 1)
    gate = int(scores.argmax()) if not tied and best > 0 else None
    parent = decision.base_index
    expected = parent if gate is None else gate
    if (
        (
            parent is not None
            and (type(parent) is not int or not 0 <= parent < len(scores))
        )
        or decision.index != expected
        or decision.update_index != gate
    ):
        raise ValueError("Inconsistent correction evidence")
    return np.array(
        [
            -1 if x is None else x
            for x in (parent, gate, expected, int(best <= 0), tied)
        ],
        np.int64,
    )


def diagnostics(keys, traces):
    lookup = {key: i for i, key in enumerate(keys)}
    if len(lookup) != len(keys) or traces.shape != (len(keys), 5):
        raise ValueError("Duplicate or missing correction trace")
    result = {}
    for mode in sorted({k.mode for k in keys}):
        mode_rows = {}
        left = [k for k in keys if k.mode == mode and k.topic == 0]
        right = [replace(k, topic=1) for k in left]
        if (
            not left
            or any(k not in lookup for k in right)
            or len(left) * 2 != sum(k.mode == mode for k in keys)
        ):
            raise ValueError("Unmatched correction history")
        x, y = [traces[[lookup[k] for k in side]] for side in (left, right)]
        mode_rows["paired"] = {
            "histories": len(left),
            "same_update": int(((x[:, 1] >= 0) & (x[:, 1] == y[:, 1])).sum()),
            "same_selection": int(((x[:, 2] >= 0) & (x[:, 2] == y[:, 2])).sum()),
        }
        for role in sorted({k.role for k in keys if k.mode == mode}):
            rows = traces[[k.mode == mode and k.role == role for k in keys]]
            fired = int((rows[:, 1] >= 0).sum())
            mode_rows[role] = {
                "n": len(rows),
                "fired": fired,
                "fire_rate": fired / len(rows),
                "changed": int((rows[:, 0] != rows[:, 2]).sum()),
                "nonpositive": int(rows[:, 3].sum()),
                "tied": int(rows[:, 4].sum()),
            }
        result[mode] = mode_rows
    return result


def forecast(state, messages):
    parent, updated, audit = [], [], []
    with update.reader() as rows:
        for m in messages:
            raw = base.endpoints(state.base, m, rows=rows)
            decision = update.resolve(state, m, rows=rows)
            audit.append(trace(decision))
            if decision.index == decision.base_index and not np.array_equal(
                raw, decision.logits
            ):
                raise ValueError("Correction changed an unmodified sentence")
            parent.append(raw)
            updated.append(decision.logits)
    return np.stack(parent), np.stack(updated), np.stack(audit)


def predict():
    spec = committed(PLAN)
    if (
        sha(PLAN) != PROTOCOL
        or sha(trained.FIT) != FIT
        or any(sha(Path(k)) != v for k, v in spec["pins"].items())
    ):
        raise ValueError("Changed transfer protocol, fit or dependency")
    receipts, probs, frozen, previous, select = prior.predict()
    if receipts != committed(prior.SEAL) or set(probs) != set(
        spec["method"]["sealed_prior_to_key"]
    ):
        raise ValueError("Changed P59 listener or public panel")
    lock, state, _ = trained.frozen_fit()
    baseline = committed(original.FIT)
    if lock["parent"] != baseline["state"] or lock["cue"] != baseline["cue"]:
        raise ValueError("Update did not inherit the registered reader")
    parent, updated, traces = forecast(state, panel.blind())
    edges = {"P58": previous, "P61": parent, "P68": updated}
    decisions = {
        reader: {k: prior.decide(v, select, p) for k, p in probs.items()}
        for reader, v in edges.items()
    }
    if any(not np.array_equal(x, decisions["P58"][k]) for k, x in frozen.items()):
        raise ValueError("P58 decision drift")
    expected = tuple(spec["method"]["axes"])
    if any(
        x.shape != expected or x.dtype != np.float32 or not np.isfinite(x).all()
        for by_arm in decisions.values()
        for x in by_arm.values()
    ):
        raise ValueError("Missing, nonfinite or imprecise forecast")
    seal = {
        "study": "P71",
        "plan": PROTOCOL,
        "source": sha(Path("scripts/v6_update_transfer.py")),
        "reader": FIT,
        "P59": sha(prior.SEAL),
        "public": panel.public_digest(),
        "margins": fingerprint(edges),
        "routes": fingerprint({"indices": traces, "topic": select}),
        "cues": receipts["cues"],
        "shape": list(expected),
        "forecasts": {
            reader: {k: fingerprint({k: x}) for k, x in by_arm.items()}
            for reader, by_arm in decisions.items()
        },
    }
    return seal, (probs, edges, decisions, select, traces)


def interventions(edges, select, probs, given):
    out = given | {
        "oracle": prior.decide(
            edges,
            select,
            np.broadcast_to(np.array([0.0, 1.0], np.float32), probs["matched"].shape),
        ),
        "exchanged": prior.decide(edges, select, probs["matched"][..., ::-1]),
    }
    if not np.array_equal(out["exchanged"], given["matched"][..., ::-1]):
        raise ValueError("Changed delivery exchange")
    return out


def checks(group, comparison):
    def low(k, m="joint8"):
        return comparison[k][m]["interval"][0]

    required = {
        "paired_gain": all(low(k) > 0 for k in ("P58", "P61", "shuffled", "exchanged")),
        "correction_gain": low("P61", "override") > 0,
        "retention": all(
            low("P61", k) >= 0 for k in ("licensed", "fixed", "core_joint8")
        ),
        "fixed_and_overridden": all(
            group["metrics"][k]["rate"] >= 0.875 for k in ("fixed", "override")
        ),
        "both_takes": all(r["hits"] > 0 for r in group["strict4_takes"]),
    }
    return required, all(low(k) > 0 for k in ("small", "wide"))


def evaluate(values, fields, counts):
    from scripts.v6_fresh_requests_metrics import metrics

    legacy = np.isin(np.arange(1, 25), prior.TEST)
    groups = {
        "all": np.ones(24, dtype=bool),
        "legacy_test": legacy,
        "legacy_development": ~legacy,
    }
    measures = {}
    rates = {}
    for subset, mask in groups.items():
        arms = {}
        for key, x in values.items():
            pred = x[mask]
            raw = metrics(pred)
            table = raw["metrics"]
            for k, n in counts.items():
                item = raw["no_rule"]["go"] if k == "no_rule" else table[k]
                if item["n"] != n * len(pred):
                    raise ValueError("Incomplete decision group")
            if subset == "all":
                rates[key] = {k: table[k]["actor_means"] for k in fields}
            arms[key] = {
                "metrics": prior._summaries(table),
                "no_rule": prior._summaries(raw["no_rule"]),
                "strict4_takes": prior._take_rates(pred, metrics),
            }
        measures[subset] = {"actors": int(mask.sum()), "arms": arms}
    return measures, rates


def compare(a, b):
    return {k: prior.difference(a[k], b[k]) for k in a}


def parity(prior_groups, observed):
    if prior_groups.keys() != observed.keys():
        raise ValueError("Different historical subsets")
    for k, subset in observed.items():
        reference = prior_groups[k]
        if (
            subset["actors"] != reference["actors"]
            or subset["arms"].keys() != reference["arms"].keys()
        ):
            raise ValueError("Historical actors or controls changed")
        for arm, values in subset["arms"].items():
            expected = {
                m: v for m, v in reference["arms"][arm].items() if m != "acoustic"
            }
            if values != expected:
                raise ValueError("Earlier reader did not reproduce prior measures")


def score():
    expected = committed(SEAL)
    receipt, data = predict()
    if expected != receipt:
        raise ValueError("Blind replay mismatch")
    probs, edges, decisions, select, traces = data
    keys = panel.key()
    if not np.array_equal(select, [k.topic for k in keys]):
        raise ValueError("Public and hidden request identities differ")
    counts = committed(PLAN.with_name("fresh_requests_plan.json"))["metrics"][
        "n_per_actor"
    ]
    config = committed(PLAN)
    groups = {}
    rates = {}
    comparisons = {}
    for name, v in edges.items():
        forecasted = interventions(v, select, probs, decisions[name])
        if set(forecasted) != set(config["method"]["arms"]):
            raise ValueError("Missing transfer control")
        groups[name], rates[name] = evaluate(
            forecasted, config["score"]["paired"], counts
        )
        comparisons[name] = {
            k: compare(rates[name]["matched"], a)
            for k, a in rates[name].items()
            if k != "matched"
        }
    parity(committed(prior.SCORE)["groups"], groups.pop("P58"))
    paired = {
        n: {k: compare(arm, rates[n][k]) for k, arm in rates["P68"].items()}
        for n in ("P58", "P61")
    }
    required, scale = checks(
        groups["P68"]["all"]["arms"]["matched"],
        comparisons["P68"] | {n: v["matched"] for n, v in paired.items()},
    )
    return {
        "study": "P71",
        "seal": sha(SEAL),
        "P59": sha(prior.SCORE),
        "P58_exact": True,
        "gate": diagnostics(keys, traces),
        "groups": groups,
        "matched_minus": comparisons,
        "P68_minus": paired,
        "checks": required,
        "evidence": all(required.values()),
        "scale_gain": scale,
        "promotion": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("predict", "verify", "score", "replay"))
    stage = parser.parse_args().action
    path = SEAL if stage in ("predict", "verify") else SCORE
    save = stage in ("predict", "score")
    if save and (path.exists() or SCORE.exists()):
        raise FileExistsError(path)
    result = predict()[0] if path == SEAL else score()
    if save:
        write_once(path, result)
    elif committed(path) != result:
        raise ValueError("Staged P71 receipt mismatch")
    print("P71", stage, digest(path), result.get("evidence"))


if __name__ == "__main__":
    main()
