import argparse
import base64
import json
from collections import Counter
from pathlib import Path

from scripts import reasoning_requests as spec
from scripts import reasoning_requests_job as job
from scripts import reasoning_requests_score as grade
from scripts.reasoning_requests import require, sha
from scripts.v6_rav_ratings_data import committed

PIN = spec.REGISTRY / "predictions.json"
OUTPUT = spec.REGISTRY / "scores.json"


def validate_blind(labels, replies, masks, lookup):
    fields = {"id", "user", "facts", "reply"}
    require(all(set(m) == fields for m in masks), "Treatment leakage in review ballot")
    require(
        len(masks) == len(lookup) and {m["id"] for m in masks} == set(lookup), "Wrong ballot IDs"
    )
    entries = {r["id"]: grade.fields(r["text"]) for r in replies}
    counts = Counter(i for group in lookup.values() for i in group)
    require(
        len(labels) == len(replies) == len(entries) == 480
        and entries.keys() == labels.keys()
        and counts == Counter(list(labels)),
        "Changed review coverage",
    )
    seen = set()
    for m in masks:
        subset = lookup[m["id"]]
        shown = (m["user"], m["facts"], m["reply"])
        signature = spec.key(shown)
        require(subset and signature not in seen, "Repeated or empty audit entry")
        seen.add(signature)
        for i in subset:
            _, trial = labels[i]
            parsed = entries[i]
            require(
                (trial.scene.user, trial.facts, parsed["reply"] if parsed else None) == shown,
                "Audit exposure changed",
            )
    return {
        "occurrences": len(entries),
        "distinct": len(seen),
        "unparsed": sum(v is None for v in entries.values()),
    }


def by_group(scores):
    source = scores["by_situation"]
    require(set(source) == set(spec.ARMS), "Missing assignment")
    result = {}
    for arm, items in source.items():
        require(set(items) == set(range(24)), "Missing situations")
        fields = ("joint", "complete", "both_moves", "both_worlds")
        require(
            all(scores["totals"][arm][f] == sum(v[f] for v in items.values()) for f in fields),
            "Stratified counts disagree",
        )
        for variable in ("form", "card", "new_operation"):
            groups = result.setdefault(variable, {})
            for i, row in items.items():
                require(row[variable] == source["learned"][i][variable], "Misaligned comparison")
                group = groups.setdefault(str(row[variable]), {})
                summary = group.setdefault(arm, {"n": 0, **dict.fromkeys(fields, 0)})
                summary["n"] += 1
                for field in fields:
                    summary[field] += row[field]
    return result


def proof():
    pin = sha(job.LOCK.read_bytes())
    plan = job.verified(pin)
    root = job.HOME / pin
    raw = (root / "predictions.json").read_bytes()
    receipt = json.loads(raw)
    require(
        set(receipt) == {"job", "lock", "receipt", "utc"} and receipt["lock"] == pin,
        "Unknown request checkpoint",
    )
    sealed = (root / "return.json").read_bytes()
    require(sha(sealed) == receipt["receipt"], "Modified remote output")
    data = json.loads(sealed)
    require(
        data["job"] == receipt["job"]
        and data["lock"] == pin
        and data["ok"] is True
        and data["generations"] == 480
        and data["steps"] == 48
        and sha(base64.b64decode(data["ciphertext"], validate=True)) == data["ciphertext_sha256"]
        and data["packet"] == sha((root / "public.json").read_bytes())
        and data["revision"] == plan["revision"],
        "Binding failure",
    )
    record = {
        **receipt,
        "prediction_pin": sha(raw),
        "network": {
            k: data[k]
            for k in (
                "packet",
                "revision",
                "prefix_sha256",
                "ciphertext_sha256",
                "train_token_pin",
                "stress_token_pin",
                "train_tokens",
                "torch",
                "generations",
                "steps",
            )
        },
    }
    return record, data, root


def recount(record, data, root):
    require(record == committed(PIN.relative_to(spec.ROOT)), "Uncommitted held replies")
    home = root / "local"
    sealed = base64.b64decode(data["ciphertext"], validate=True)
    payload = job.decrypt(root, sealed)
    require(sha(payload) == data["plaintext_sha256"], "Raw replay failure")
    parsed = json.loads(payload)
    codes = (home / "prefix.f32le").read_bytes()
    require(
        len(codes) == 32768
        and sha(codes) == data["prefix_sha256"]
        and codes == base64.b64decode(parsed["codes"], validate=True),
        "Changed prefix",
    )
    replies = json.loads((home / "outputs.json").read_bytes())
    require(replies == parsed["outputs"] and parsed["job"] == record["job"], "Local reply edit")
    _, labels = spec.package()
    stats = json.loads(spec.PROTOCOL.read_bytes())["analysis"]
    scores = grade.score(labels, replies, stats["quality_screen"])
    require(
        scores
        == json.loads(
            (home / "scores.json").read_bytes(),
            object_hook=lambda d: {int(k) if k.isdecimal() else k: v for k, v in d.items()},
        ),
        "Raw replay did not reproduce scores",
    )
    require(
        sum(r["generated_tokens"] for r in scores["totals"].values()) == data["new_tokens"],
        "Generation accounting",
    )
    files = {k: (home / (k + ".json")).read_bytes() for k in ("masked", "assignment")}
    ballot = validate_blind(
        labels, replies, json.loads(files["masked"]), json.loads(files["assignment"])
    )
    runtime = {
        k: data[k]
        for k in (
            "device",
            "start_epoch",
            "finish_epoch",
            "peak_bytes",
            "generation_seconds",
            "new_tokens",
            "first_token_batches",
            "full_batches",
            "groups",
        )
    }
    return {
        "predictions": sha(PIN.read_bytes()),
        "code": sha(Path(__file__).read_bytes()),
        "review": {**ballot, "files": {k: sha(v) for k, v in files.items()}},
        "runtime": runtime,
        "analysis": stats,
        "totals": scores["totals"],
        "comparisons": scores["learned_minus"],
        "subgroups": by_group(scores),
    }


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("freeze", "score", "verify"))
    mode = cli.parse_args().action
    record, data, root = proof()
    if mode == "freeze":
        job.save(PIN, record)
        print(record["job"], record["prediction_pin"])
        return
    result = recount(record, data, root)
    if mode == "score":
        job.save(OUTPUT, result)
    else:
        require(result == committed(OUTPUT.relative_to(spec.ROOT)), "Changed aggregate")
    print(
        sha(OUTPUT.read_bytes()),
        result["review"]["distinct"],
        {k: r["complete"] for k, r in result["totals"].items()},
    )


if __name__ == "__main__":
    main()
