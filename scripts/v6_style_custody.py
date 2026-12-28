from __future__ import annotations

import argparse
import os
import re
import subprocess

from scripts import reasoning_styletalk_audio as au
from scripts import reasoning_styletalk_fit_recovery as recovery
from scripts import v6_style_export as export
from scripts.reasoning_direct_store import (
    ROOT,
    digest,
    file_hash,
    read,
    require,
    save,
    sha,
)
from scripts.reasoning_styletalk import SOURCE, read_pinned
from scripts.reasoning_styletalk_custodian import count_only
from scripts.reasoning_styletalk_release import git_blob, parse_rows, training_bytes
from scripts.v6_style_handoff import geometry

STUDY = ROOT / "experiments/encoder_v6"
PLAN = STUDY / "style_handoff_plan.json"
LOCK = STUDY / "style_custody_registration.json"
TRAIN = au.DESIGN.with_name("train_audio.json")
WORK = SOURCE / "blind_release"
RECOVERY = "c3c66bb3cb4194cc0ad75777db29c41dba78e80097fb4f3124dd262dbe66db77"
FREEZE = "c9548f278d161304a0fa891c9482804b039f63cc"
AUDIO = "947cb6bafb6fbad9d1f8656ad6ebc379e6f0ce682b9f539d6a54f87f5acecb96"


def regular(path):
    require(path.resolve() == path and path.is_file(), "unsafe_source")
    return file_hash(path)


def tracked(path):
    name = str(path.relative_to(ROOT))
    require(path.is_file() and path.resolve() == path, "source_path")
    version = (
        subprocess.check_output(
            ["git", "rev-parse", "--verify", "HEAD:" + name],
            cwd=ROOT,
            timeout=4,
            stdin=subprocess.DEVNULL,
        )
        .decode()
        .strip()
    )
    payload = path.read_bytes()
    require(git_blob(payload) == version, "uncommitted")
    return sha(payload)


def check_fit(folder, guard_hash, config, registration, lock, freeze):
    guard = read(folder / "guard.json")
    require(
        regular(folder / "guard.json") == guard_hash
        and guard["ok"] is True
        and not guard.get("stop"),
        "guard",
    )
    for key in ("training", "checks", "predictor", "convergence"):
        require(regular(folder / (key + ".json")) == guard[key], "fit_digest")
    require(read(folder / "checks.json")["passed"] == 21, "tests")
    run = read(folder / "training.json")
    require(
        run["freeze"] == freeze
        and run["lock"] == lock
        and run["training_only"] is True
        and run["held_access"] is False,
        "training_provenance",
    )
    final = read(folder / "predictor.json")
    require(
        final == run["final"]
        and final["training_only"] is True
        and digest(final) == guard["predictor"] == run["predictor"]
        and final["registration"] == registration,
        "predictor_identity",
    )
    proof = run["solver_proof"]
    calls = read(folder / "convergence.json")
    require(
        proof["sha256"] == guard["convergence"]
        and proof["total"] == len(calls) == 180
        and proof["maxiter"] == 2400
        and proof["all_successful"] is True
        and all(
            c["success"] is True
            and c["finite"] is True
            and type(c["iterations"]) is int
            and 0 <= c["iterations"] <= 2400
            for c in calls
        ),
        "convergence",
    )
    oof = run["oof"]
    require(
        regular(folder / "oof_lock.json") == digest(oof) == final["oof_lock"]
        and len(oof["folds"]) == 5
        and regular(folder / "partition.json") == oof["partition"],
        "oof_identity",
    )
    for index, fold in enumerate(oof["folds"]):
        name = f"fold_{index}.jsonl"
        require(
            fold["fold"] == index
            and fold["file"] == name
            and regular(folder / name) == fold["sha256"],
            "fold",
        )
    metrics = run["metrics"]
    require(
        regular(folder / "comparison.json") == final["comparison"] == digest(metrics)
        and metrics["pairs"] == config["population"]["pairs"] == 83
        and metrics["order_effects"] == 0,
        "comparison",
    )
    simple = max(config["population"]["priority"], key=metrics["complete"].__getitem__)
    require(
        simple == final["selected"] == metrics["selected"] and final["primary"] == "small_soft",
        "selection",
    )
    require(set(final["pins"]) == {"weights.npz", "dictionary.json"}, "unexpected_weights")
    for file, pin in final["pins"].items():
        require(regular(folder / "final" / file) == pin, "changed_weights")
    return {
        "guard": guard_hash,
        "predictor": guard["predictor"],
        "selected": simple,
        "training": guard["training"],
        "convergence": guard["convergence"],
        "oof": final["oof_lock"],
        "comparison": final["comparison"],
        "primary": final["primary"],
    }


def train_records(train, manifest, expected, count):
    require(regular(manifest) == expected, "current_inventory")
    data = read(manifest)
    names = [r.question_path for group in train.values() for r in group]
    require(
        len(names) == len(set(names)) == len(data) == count
        and {au.key_for(name) for name in names} == data.keys(),
        "train_members",
    )
    require(all(geometry(m) for m in data.values()), "train_format")
    return {name: data[au.key_for(name)] for name in names}


def has_value(obj, pin):
    if isinstance(obj, dict):
        return any(has_value(v, pin) for v in obj.values())
    if isinstance(obj, list):
        return any(has_value(v, pin) for v in obj)
    return obj == pin


def authorize(path, pin):
    require(path == LOCK and tracked(path) == pin, "custody_registration")
    lock = read(path)
    require(
        lock["condition"] == "committed_training_success_only" and tracked(PLAN) == lock["handoff"],
        "handoff",
    )
    require(
        set(lock["code"])
        == {"scripts/v6_style_" + k + ".py" for k in ("handoff", "export", "custody")},
        "code_scope",
    )
    for filename, value in lock["code"].items():
        require(tracked(ROOT / filename) == value, "code_pin")
    config, _ = recovery.verified(RECOVERY)
    require(tracked(recovery.LOCK) == RECOVERY and tracked(au.DESIGN) == AUDIO, "registered")
    require(re.fullmatch(r"\d{8}T\d{12}Z", lock["attempt"]), "attempt")
    receipt = ROOT / lock["receipt"]
    require(
        receipt.parent == recovery.PLAN.parent and tracked(receipt) == lock["receipt_sha256"],
        "fit_receipt",
    )
    summary = read(receipt)
    fit = check_fit(
        recovery.WORK / lock["attempt"],
        lock["guard"],
        config,
        tracked(recovery.PLAN),
        RECOVERY,
        FREEZE,
    )
    for key in ("guard", "training", "predictor", "convergence"):
        require(has_value(summary, fit[key]), "unbound_training_proof")
    require(fit["selected"] == lock["selected"], "training_control")
    require(tracked(TRAIN) == lock["audio"] and tracked(au.CENSUS) == lock["census"], "lineage")
    return fit


def release(path, pin):
    fit = authorize(path, pin)
    config, prior = au.frozen(AUDIO)
    inputs = training_bytes(prior)
    train, _ = parse_rows(inputs)
    original = read(TRAIN)
    manifest = ROOT / original["attempt"] / "current/manifest.json"
    require(
        manifest.resolve().is_relative_to(au.WORK) and original["guard"]["ok"] is True,
        "train_origin",
    )
    records = train_records(train, manifest, original["inventory"]["collection"], 1838)
    census = read(au.CENSUS)
    raw = read_pinned(SOURCE / "eval.csv", 394205, census["csv_sha256"])
    require(len(raw) == 394205, "held_length")
    check = count_only(inputs, raw, prior)
    require(all(value == census[key] for key, value in check.items()), "census_changed")
    held, _ = parse_rows(raw)
    require(
        len(held) == 480
        and sum(map(len, held.values())) == 858
        and check["denominator"] == 342
        and check["counts"]["arity"]["2"]["clean_groups"] == 324,
        "denominator",
    )
    floor = prior["decision"]["min_effective_n"]
    require(floor == read(PLAN)["counts"]["minimum_effective_dyads"] == 307, "eligibility")
    outcome = export.build(
        SOURCE / "audio.tar.gz",
        config,
        train,
        held,
        records,
        WORK / "restricted",
        WORK / "blind",
        floor,
    )
    require(
        fit == authorize(path, pin)
        and regular(manifest) == original["inventory"]["collection"]
        and regular(SOURCE / "eval.csv") == census["csv_sha256"],
        "changed_during_release",
    )
    verify(outcome)
    return {
        "version": 1,
        "registration": pin,
        "fit": fit,
        "release": outcome,
        "annotations": census["csv_sha256"],
        "archive": config["archive"]["sha256"],
        "prior": original["inventory"]["collection"],
        "response_pcm_checked": False,
        "voice_identity_available": False,
    }


def verify(outcome):
    require(regular(WORK / "restricted/ledger.json") == outcome["ledger"], "private_ledger")
    require(read(WORK / "restricted/eligibility.json") == outcome["coverage"], "private_counts")
    export.verify(WORK / "blind", outcome)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["authorize", "release", "verify"])
    parser.add_argument("--pin", required=True)
    args = parser.parse_args()
    if args.action == "authorize":
        print(authorize(LOCK, args.pin)["predictor"])
        return
    output = WORK / "outcome.json"
    if args.action == "release":
        require(not WORK.exists() and not WORK.is_symlink(), "prior_export")
        save(output, release(LOCK, args.pin))
    else:
        stored = read(output)
        require(
            stored["registration"] == args.pin and authorize(LOCK, args.pin) == stored["fit"],
            "identity",
        )
        verify(stored["release"])
    print(regular(output))


if __name__ == "__main__":
    os.umask(0o077)
    main()
