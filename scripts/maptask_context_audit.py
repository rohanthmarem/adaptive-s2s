from __future__ import annotations

import json

from scripts.maptask_context_report import (
    CONFIG,
    DIR,
    FIT_DIR,
    LOCK,
    check,
    common_surfaces,
    comparison,
    encode,
    freeze,
    load_records,
    pairs,
    scored,
)
from scripts.maptask_context_sensitivity import FOLDER, ORIGINAL, STEPS, VIEWS
from scripts.maptask_download import checksum, read_checked, save
from scripts.maptask_open_report import counts, paired
from scripts.maptask_report import rounded

DIGESTS = {
    "full": "546b1ee52caf88a1e4de79084e5d1e6f5e0f9d3f5c63bbf3101a89f0e162847e",
    "none": "ba5dcec3c4c5c6685471aba8d4771c41dbcd42bff3909857328268feba32722f",
}
BUDGET = str(CONFIG["request_budget"])
DESTINATION = DIR / "maptask_context_sensitivity.json"


def validate(view, old, new):
    if new["original"] != ORIGINAL or new["arm"] != "alpha157/" + view or new["maxiter"] != STEPS:
        raise ValueError("Invalid sensitivity comparison")
    if old["rules"] != new["rules"] or set(old["fits"]) != set(new["fits"]):
        raise ValueError("Original cuts or training folds changed")
    for key in ("rules", "recalibrated"):
        payload = {**old, **new, "rules": new[key]}
        check(new["arm"], payload, old["ids"])
    for name, fit in new["fits"].items():
        if (
            old["fits"][name]["n"] != fit["n"]
            or fit["iterations"] > STEPS
            or (not fit["success"] and fit["iterations"] != STEPS)
        ):
            raise ValueError("Invalid optimization record")


def evidence(rows, pairs_by_subset, result, original):
    rank, posterior, acts = result
    refs = {r["id"]: r for r in rows}
    agree = counts(rows, acts)
    return {
        "request": {
            k: agree[k]
            for k in (
                "n",
                "request_calls",
                "request_precision",
                "request_recall",
                "instruction_to_request",
                "other_to_request",
                "nonrequest_to_request",
            )
        },
        "action_changes": sum(acts[k] != original[2][k] for k in refs),
        "request_changes": sum((acts[k] == 1) != (original[2][k] == 1) for k in refs),
        "mean_absolute_posterior_change": sum(abs(posterior[k] - original[1][k]) for k in refs) / len(refs),
        "matched": {name: paired(refs, examples, rank, acts) for name, examples in pairs_by_subset.items()},
    }


def audit():
    lock = freeze()
    if encode(lock) != read_checked(LOCK, ORIGINAL):
        raise ValueError("Original experiment changed")
    data = {}
    for view in VIEWS:
        old = json.loads(
            read_checked(FIT_DIR / "alpha157" / (view + ".json"), lock["scores"]["alpha157/" + view])
        )
        new = json.loads(read_checked(FOLDER / (view + ".json"), DIGESTS[view]))
        validate(view, old, new)
        if checksum(FOLDER / (view + ".npz")) != new["model"]:
            raise ValueError("Sensitivity model changed")
        data[view] = (old, new)
    rows = load_records("dev")
    refs = {r["id"]: r for r in rows}
    subsets = pairs(rows, common_surfaces("target"))
    output = {
        "original": ORIGINAL,
        "sensitivity": DIGESTS,
        "maxiter": STEPS,
        "budget": float(BUDGET),
        "fits": {},
        "rules": {},
        "comparisons": {},
        "scores": {},
    }
    results = {}
    for view, (old, new) in data.items():
        output["fits"][view] = {
            k: {**stat, "objective_decrease": old["fits"][k]["objective"] - stat["objective"]}
            for k, stat in new["fits"].items()
        }
        output["rules"][view] = {name: new[name][BUDGET] for name in ("rules", "recalibrated")}
        baseline = scored(rows, old["scores"]["dev"]["target"], old["rules"][BUDGET])
        for key, variant in new["scores"].items():
            for name in ("rules", "recalibrated"):
                arm = f"{name}/{view}/{key}"
                result = scored(rows, variant["target"], new[name][BUDGET])
                results[arm] = result
                ref = (
                    baseline
                    if key == "dev"
                    else scored(rows, old["scores"][key]["target"], old["rules"][BUDGET])
                )
                output["scores"][arm] = evidence(rows, subsets, result, ref)
    for name in ("rules", "recalibrated"):
        output["comparisons"][name] = comparison(
            refs, subsets["primary"], results[name + "/full/dev"], results[name + "/none/dev"]
        )
    return rounded(output)


if __name__ == "__main__":
    save(DESTINATION, encode(audit()))
    print(checksum(DESTINATION))
