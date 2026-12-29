import argparse
from pathlib import Path

import numpy as np

from scripts import v6_delivery_pool_score as previous
from scripts import v6_synthetic_voice_fit as fit
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

measures = previous.measures
plan = fit.DESIGN
main = plan["primary"]
earlier = plan["earlier"]
reference = plan["reference"]
required = plan["required"]
HERE = Path("scripts/v6_synthetic_voice_score.py")


def assign(probabilities, ids, previous_choices, keep):
    count = len(ids)
    k = fit.probe.K
    if (
        not probabilities
        or not count
        or count % 2
        or not keep
        or len(set(keep)) != len(keep)
        or probabilities.keys() & set(keep)
        or len(previous_choices) != count
        or any(
            q.shape != (count, k)
            or not np.isfinite(q).all()
            or q.min() < 0
            or not np.allclose(q.sum(1), 1, rtol=0, atol=1e-8)
            for q in probabilities.values()
        )
    ):
        raise ValueError("Invalid condition or precomputed answer count")
    chosen = {name: q.argmax(1) for name, q in probabilities.items()}
    choices = []
    for i, (grid, prior) in enumerate(zip(ids, previous_choices, strict=True)):
        if (
            set(grid) != set(fit.probe.NAMES)
            or len(set(grid.values())) != k
            or grid != ids[i ^ 1]
            or not set(keep) <= prior.keys()
            or any(prior[key] not in grid.values() for key in keep)
        ):
            raise ValueError("Ambiguous prompt or incomplete prior response")
        row = {name: grid[fit.probe.NAMES[values[i]]] for name, values in chosen.items()}
        choices.append(row | {key: prior[key] for key in keep})
    return choices


def compare(records, groups):
    interval = plan["interval"]
    draws = measures.bootstrap(groups, interval["draws"], interval["seed"])
    left = records[main]
    return {
        name: {
            metric: measures.contrast(
                [r[metric] for r in left], [r[metric] for r in right], groups, draws
            )
            for metric in previous.METRICS
        }
        for name, right in records.items()
        if name != main
    }


def gate(summary, effects):
    study = summary[main]
    ref = summary[reference]

    def lower(name):
        return effects[name]["free"]["interval"][0] > 0

    checks = {
        "complete": all(
            r["pairs"] == plan["split"]["test"] and not (r["failed"] or r["empty"] or r["invalid"])
            for r in summary.values()
        ),
        "no_extra_truncations": study["limited"]
        <= ref["limited"] + required["more_truncations_allowed"],
        "free_delta": effects[reference]["free"]["delta"] >= required["primary_free_delta_min"],
        "lower_bound": lower(reference),
        "rank_noninferior": study["both"] - ref["both"]
        >= required["rank_delta_min"] * ref["pairs"],
        "older": study["free"] >= summary[earlier]["free"],
    }
    checks.update({f"above_{k}": lower(k) for k in required["free_above_by_interval"]})
    passed = all(checks.values())
    return {
        "checks": checks,
        "passed": passed,
        "promote": False,
        "attribution": {
            "adaptation": passed and lower("raw"),
            "depth": passed and lower("shallow"),
            "strong_reference": passed and lower(earlier),
        },
        "fresh": False,
        "human": False,
    }


def evaluate(variant, index, panel, baseline, context, ids, choices):
    matched = previous.unpack(variant, ids, choices)
    text = []
    for j, row in enumerate(baseline):
        x, y = panel[j // 2]
        if x["teacher_response"] == y["teacher_response"] and "scores" in row:
            row = row | {"scores": [row["scores"][index]] * 2}
        text.append(row)
    return previous.grade(matched, panel, text, context)


def attribute(records, panel, probabilities):
    targets = np.array([fit.probe.NAMES.index(r["delivery"]) for pair in panel for r in pair])
    if set(probabilities) != set(records):
        raise ValueError("Changed recognition methods")
    results = {}
    for method, q in probabilities.items():
        results[method] = measures.recognition(targets, q)
        guesses = q.argmax(1).reshape(-1, 2)
        for row, y, t in zip(records[method], guesses, targets.reshape(-1, 2), strict=True):
            row["identified_both"] = int(np.array_equal(y, t))
            row["identified_reverse"] = int(np.array_equal(y, t[::-1]))
    return results


def score():
    fit.design()
    values = fit.posterior()
    previous_report = previous.data.read("pool_test")
    keep = plan["controls"]["existing"]
    variants, audit, choices, ids, baseline, panel = previous.grid.ledger("verify")
    groups = [a["family_id"] for a, _ in panel]
    if (
        len(panel) != plan["split"]["test"]
        or len(set(groups)) != plan["families"]
        or len(variants) != 2
        or audit | {"slot_invariant": True} != previous_report["audit"]
        or any(a["family_id"] != b["family_id"] for a, b in panel)
    ):
        raise ValueError("Changed held population")
    selected = assign(values, ids, choices, keep)
    context = previous.language()
    args = (panel, baseline, context, ids, selected)
    records, tones = evaluate(variants[0], 0, *args)
    if (records, tones) != evaluate(variants[1], 1, *args):
        raise ValueError("Duplicate answer ordering affects the comparison")
    if any(
        r["duplicate"] and any(r[k] for k in ("free", "both", "joint", "reversed"))
        for rows in records.values()
        for r in rows
    ):
        raise ValueError("Duplicate reply credited")
    summary = {k: measures.summarize(rows) for k, rows in records.items()}
    older = previous.pool.posteriors()
    recognition = attribute(records, panel, values | {k: older[k] for k in keep})
    if any(
        summary[k] != previous_report["arms"][k]
        or recognition[k] != previous_report["recognition"][k]
        for k in keep
    ):
        raise ValueError("Earlier reply controls did not reproduce")
    effects = compare(records, groups)
    family = {
        k: {metric: previous.family_mean(rows, groups, metric) for metric in previous.METRICS}
        for k, rows in records.items()
    }
    return {
        "files": {
            str(p): fit.data.ps.committed(p)
            for p in (
                HERE,
                fit.HERE,
                fit.data.PLAN,
                fit.data.receipt("predictions"),
                previous.data.receipt("pool_test"),
            )
        },
        "arms": summary,
        "recognition": recognition,
        "by_tone": tones,
        "effects": effects,
        "families": len(set(groups)),
        "family_balanced": family,
        "audit": audit | {"slot_invariant": True, "older_replays": len(keep)},
        "gate": gate(summary, effects),
    }


def main_result(verify):
    path = fit.data.receipt("test")
    if path.exists() and not verify:
        raise FileExistsError("Test report sealed")
    result = score()
    if verify:
        if committed(path) != result:
            raise ValueError("Reply report differs after replay")
    else:
        write_once(path, result)
    for name, r in result["arms"].items():
        print(name, result["recognition"][name]["hits"], r["both"], r["free"], r["limited"])
    print(result["effects"][reference]["free"], result["gate"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    main_result(parser.parse_args().verify)
