import argparse
import json
import math
import statistics
from pathlib import Path

from scripts.v6_cache import digest
from scripts.v6_track import CORPORA, PROTOCOL, REPORTS, WORK, candidates, entries, rank

DEV = REPORTS / "development.json"
LOCK = REPORTS / "affect_selection.json"
REFERENCE = REPORTS / "reference.json"
LABELS = "labels_medium"
GUIDED = "guided_medium232"
COMPARATORS = (LABELS, "medium232", "resume_medium232", GUIDED, "rehearse157")
SCORER = Path("scripts/v6_evaluate.py")


def read(path):
    return json.loads(path.read_bytes())


def lock(path, selection):
    payload = json.dumps(selection, indent=2, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text() != payload:
            raise ValueError(f"Conflicting frozen result {path}")
        return
    with path.open("x") as f:
        f.write(payload)


def decision(data):
    if data["phase"] != "development":
        raise ValueError("Development selection only")
    rows = {k: arm["runs"] for k, arm in data["families"].items()}
    for family, members in rows.items():
        for label, row in members.items():
            if (
                label != f"{family}_{row['seed']}"
                or row["WA"] != statistics.mean(row[k] for k in CORPORA)
                or any(not 0 <= row[k] <= 1 for k in CORPORA)
                or not math.isfinite(row["CE"])
            ):
                raise ValueError("Invalid run")
    ranked = rank(rows)
    chosen = next((k for k, arm in ranked.items() if arm["eligible"]), None)
    if not chosen or chosen != data["leading_family"] or ranked != data["families"]:
        raise ValueError("Inconsistent development ranking")
    return ranked[chosen]["best_dev"]


def gate(measured, reference):
    rule = PROTOCOL["selection"]
    differences = {k: measured[k] - reference[k] for k in CORPORA}
    mean = statistics.mean(differences.values())
    return {
        "delta": differences,
        "mean_delta": mean,
        "pass": (
            mean >= rule["minimum_mean_gain_over_v5_raw"] - 1e-12
            and min(differences.values()) >= -rule["maximum_single_corpus_loss"] - 1e-12
        ),
    }


def check_labels(base, control):
    expected = dict(
        base, frozen_layers=0, teacher_weight=0, oof_weight=0, init=None, rehearsal=None
    )
    for key in ("name", "job"):
        if key in control:
            expected[key] = control[key]
    if expected != control:
        raise ValueError("Label-only training recipe differs")


def receipt(family, data):
    root = WORK / family
    manifest = read(root / "complete.json")
    if not manifest["job"]:
        raise ValueError("Missing training job")
    reports = {}
    for seed in PROTOCOL["selection"]["seeds"]:
        tag = f"{family}_{seed}"
        for ext in (".json", ".pt"):
            file = root / (tag + ext)
            if digest(file) != manifest["outputs"][file.name]:
                raise ValueError("Unverified training artifact")
        stats = read(root / (tag + ".json"))
        if (
            stats["training"]["job"] != manifest["job"]
            or stats["seed"] != seed
            or stats["training"]["name"] != family
            or stats["best_epoch"] != data["families"][family]["runs"][tag]["epoch"]
        ):
            raise ValueError("Training lineage mismatch")
        reports[seed] = stats
    return reports


def control_proof(data):
    guided = receipt(GUIDED, data)
    labels = receipt(LABELS, data)
    for seed, arm in labels.items():
        base = guided[seed]
        if (
            any(
                arm[k] != base[k]
                for k in (
                    "config",
                    "data_sha",
                    "code_sha",
                    "params",
                    "n_train",
                    "n_development",
                )
            )
            or any(
                arm[k]
                for k in ("init_sha", "rehearsal_sha", "cue_index_sha", "timeline_sha")
            )
            or not base["init_sha"]
            or not base["rehearsal_sha"]
        ):
            raise ValueError("Mismatched architectures, data or initialization")
        check_labels(base["training"], arm["training"])
    first = next(iter(labels.values()))
    return {
        k: first[k]
        for k in (
            "config",
            "params",
            "data_sha",
            "code_sha",
            "n_train",
            "n_development",
        )
    } | {"training": first["training"], "all_seeds_verified": list(labels)}


def checkpoint(family, arm):
    tag = arm["best_dev"]
    file = WORK / f"{family}_dev" / f"{tag}.pt"
    if digest(file) != arm["runs"][tag]["sha256"]:
        raise ValueError("Development checkpoint changed")
    return {"tag": tag, "path": str(file), "sha256": arm["runs"][tag]["sha256"]}


def select():
    data = read(DEV)
    active = decision(data)
    paths = candidates(WORK)
    base, groups = entries(paths)
    reference = read(REFERENCE)
    if (
        base != data["v5_sha"]
        or base != reference["v5"]
        or list(map(str, paths)) != data["sources"]
        or rank(groups) != data["families"]
    ):
        raise ValueError("Rebuild from complete validation outputs")
    family = data["leading_family"]
    selected = data["families"][family]
    comparator_data = {
        k: checkpoint(k, data["families"][k])
        for k in dict.fromkeys((family, *COMPARATORS))
    }
    return {
        "primary": active,
        "family": family,
        "checkpoints": comparator_data,
        "total_families": len(groups),
        "eligible_families": sum(a["eligible"] for a in data["families"].values()),
        "dev_gate": gate(
            selected["mean"],
            {k: reference["development"][k]["v5_raw"]["WA"] for k in CORPORA},
        ),
        "retain_v5": ["hesitation"],
        "ranking": "development_fitted_urgency",
        "labels_control": control_proof(data),
        "sources": {
            str(p): digest(p)
            for p in (
                DEV,
                REFERENCE,
                REPORTS / "protocol.json",
                Path("scripts/v6_track.py"),
                SCORER,
            )
        },
    }


def check():
    selection = read(LOCK)
    for source, sha in selection["sources"].items():
        if digest(Path(source)) != sha:
            raise ValueError("Locked evaluation input changed")
    for spec in selection["checkpoints"].values():
        if digest(Path(spec["path"])) != spec["sha256"]:
            raise ValueError("Locked checkpoint changed")
    if selection["primary"] != decision(read(DEV)):
        raise ValueError("Locked winner changed")
    return selection


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("freeze", "check"))
    args = p.parse_args()
    if args.command == "freeze":
        lock(LOCK, select())
    print(json.dumps(check()["checkpoints"], indent=2))
