import argparse
import json
import random
import re
import secrets
from collections import Counter
from pathlib import Path

from scripts import policy_grounded as study
from scripts.policy_grounded_targets import SOURCES as TARGET_SOURCES
from scripts import policy_reply_mask as original
from scripts.policy_grounded_author import (
    DELIVERIES,
    LIMIT,
    ROOT,
    digest,
    encoded,
    file_digest,
    parse,
    records,
    require,
    stamp,
)

PREDICTIONS = study.PLANS / "grounded_reply_predictions.json"
OUTPUTS = Path("out/encoder_v6/grounded_replies")
MASKED = ROOT / "masked"
PHASES = ("content", "affect")
SCHEMA = "grounded_reply_v1"
SOURCES = (
    study.PROTOCOL,
    *TARGET_SOURCES,
    study.STUDY / "selection.json",
    study.STUDY / "targets.json",
    study.STUDY / "grading.json",
    Path("scripts/policy_grounded_mask.py"),
    Path("scripts/policy_grounded_grade.py"),
    Path("scripts/policy_grounded_metrics.py"),
    Path("tests/test_policy_grounded_mask.py"),
    Path("tests/test_policy_grounded_metrics.py"),
)


def valid_hash(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) is not None


def sources():
    rules, _, _, binding = study.pinned()
    require(
        rules["study"] == "P20" and tuple(original.LABELS) == DELIVERIES
        and rules["evaluation"]["logical"] == 450,
        "Unexpected grading protocol",
    )
    files, _ = study.committed(SOURCES)
    return {**binding, **{name: digest(raw) for name, raw in files.items()}}


def clip_panel(rules, order):
    spec = rules["splits"]["val"]
    raw = (ROOT / "source" / "val.jsonl").read_bytes()
    panel = study.checked_panel("val", raw, spec, order)
    fields = ("speaker", "script_id", "history", "script_text", "delivery")
    visible = {
        "clips": [{k: clip[k] for k in fields} for clip in panel["clips"]],
        "pairs": [list(p) for p in panel["pairs"]],
        "expressive_pairs": [list(p) for p in panel["expressive_pairs"]],
    }
    original.validate_panel(visible, spec)
    return visible


def projection(raw, arms, clips):
    rows = records(raw)
    expected = [(a, i) for a in arms for i in range(len(clips))]
    require(len(rows) == len(expected), "Missing or extra replies")
    replies = {a: {"texts": [], "limited": [], "lengths": []} for a in arms}
    for row, (arm, i) in zip(rows, expected, strict=True):
        require(
            set(row) == {"arm", "i", "text", "n", "limited"}
            and row["arm"] == arm and type(row["i"]) is int and row["i"] == i
            and isinstance(row["text"], str) and type(row["limited"]) is bool
            and type(row["n"]) is int and 1 <= row["n"] <= LIMIT
            and (not row["limited"] or row["n"] == LIMIT)
            and (row["n"] > 1 or not row["text"]),
            "Decoded reply order, length or schema changed",
        )
        replies[arm]["texts"].append(row["text"])
        replies[arm]["limited"].append(row["limited"])
        replies[arm]["lengths"].append(row["n"])
    return replies


def checked_predictions(record, targets, order, arms):
    require(
        re.fullmatch("[a-f0-9]{32}", record["job"])
        and record["targets"] == targets and record["order"] == order
        and isinstance(record["outputs"], dict)
        and all(
            name and name not in (".", "..") and Path(name).name == name and valid_hash(value)
            for name, value in record["outputs"].items()
        )
        and all(f"{arm}.npz" in record["outputs"] for arm in arms),
        "Changed job, targets, validation order or prediction archive inventory",
    )


def load_export(request):
    require(
        set(request) == {"predictions", "decoded", "exporter", "blob"}
        and all(valid_hash(request[k]) for k in ("predictions", "decoded"))
        and re.fullmatch(r"scripts/v6_grounded[a-z0-9_]*\.py", request["exporter"])
        and re.fullmatch("[a-f0-9]{40}", request["blob"]),
        "Missing predictions or exporter binding",
    )
    rules, manifest, _, _ = study.pinned()
    files, blobs = study.committed([PREDICTIONS, request["exporter"]])
    raw = files[str(PREDICTIONS)]
    require(
        digest(raw) == request["predictions"] and blobs[request["exporter"]] == request["blob"],
        "Prediction receipt or exporter changed",
    )
    record = parse(raw)
    selection, selected = study.locked("selection")
    targets, target_sha = study.locked("targets")
    arms = rules["evaluation"]["arms"]
    order = manifest["inputs"]["val"]["order"]
    require(
        targets["binding"]["selection"] == selected and selection["panels"]["val"]["order"] == order
        and selection["tokenizer"] == manifest["tokenizer"]["tokenizer.json"],
        "Inconsistent panel or tokenizer",
    )
    checked_predictions(record, target_sha, order, arms)
    directory = OUTPUTS / record["job"]
    for arm in arms:
        name = f"{arm}.npz"
        require(file_digest(directory / name) == record["outputs"][name], "Prediction array changed")
    decoded = (directory / "decoded.jsonl").read_bytes()
    require(digest(decoded) == request["decoded"], "Decoded export changed")
    panel = clip_panel(rules, order)
    return panel, projection(decoded, arms, panel["clips"])


def distinct(panel, replies):
    return {
        original.display_key(clip, text)
        for output in replies.values()
        for clip, text in zip(panel["clips"], output["texts"], strict=True)
        if not original.screened(text)
    }


def masked_rows(keys, phase, nonce):
    require(phase in PHASES and valid_hash(nonce), "Invalid review phase or nonce")

    def rank(purpose, key):
        return stamp([SCHEMA, nonce, phase, purpose, key])

    ordered = sorted(keys, key=lambda key: rank("order", key))
    repeat = set(sorted(keys, key=lambda key: rank("repeat", key))[:50])
    sequence = []
    for i, key in enumerate(ordered):
        sequence.append(key)
        offset = ordered[(i + len(ordered) // 2) % len(ordered)]
        if offset in repeat:
            sequence.append(offset)
    rng = random.Random(rank("identifiers", len(sequence)))
    ids = rng.sample(range(10000, 100000), len(sequence))
    return {phase[0].upper() + str(i): key for i, key in zip(ids, sequence, strict=True)}


def rows_for(packet, phase, count):
    require(phase in PHASES and isinstance(packet, list), "Unexpected grade packet")
    rows = {}
    for item in packet:
        require(
            set(item) == {"id", "history", "script_text", "reply"}
            and re.fullmatch(phase[0].upper() + "[0-9]{5}", item["id"]) and item["id"] not in rows
            and original.valid_history(item["history"]) and isinstance(item["script_text"], str)
            and item["script_text"].strip() and isinstance(item["reply"], str)
            and not original.screened(item["reply"]),
            "Invalid masked item or visible metadata",
        )
        rows[item["id"]] = original.display_key(item, item["reply"])
    times = Counter(rows.values())
    require(
        len(times) == count and max(times.values(), default=0) <= 2
        and len(rows) == count + min(count, 50),
        "Incomplete distinct set or repeat pool",
    )
    return rows


def packed(value):
    return encoded(value) + b"\n"


def commitment(reveal_sha):
    require(valid_hash(reveal_sha), "Invalid reveal key")
    return stamp([SCHEMA, "reveal", reveal_sha])


def packets(request, nonce, panel, replies, binding):
    keys = distinct(panel, replies)
    payload = {
        name: list(original.display(masked_rows(keys, name, nonce)))
        for name in PHASES
    }
    for name, packet in payload.items():
        require(set(rows_for(packet, name, len(keys)).values()) == keys, "Masked projection changed")
    reveal = {"nonce": nonce, "request": request}
    receipt = {
        "schema": SCHEMA, "sources": binding, "distinct": len(keys),
        "commitment": commitment(digest(packed(reveal))),
        "files": {name: digest(packed(value)) for name, value in payload.items()},
    }
    return {"reveal": reveal, **payload, "receipt": receipt}


def verified(name, sha):
    require(valid_hash(sha) and name in (*PHASES, "receipt", "reveal"), "Release required")
    raw = (MASKED / f"{name}.json").read_bytes()
    require(digest(raw) == sha, "Wrong release or changed file")
    value = parse(raw)
    require(packed(value) == raw, "Noncanonical projection")
    return value


def receipt(sha):
    item = verified("receipt", sha)
    require(
        set(item) == {"schema", "sources", "distinct", "files", "commitment"}
        and item["schema"] == SCHEMA and item["sources"] == sources() and valid_hash(item["commitment"])
        and type(item["distinct"]) is int and 0 <= item["distinct"] <= 450
        and set(item["files"]) == set(PHASES) and all(map(valid_hash, item["files"].values())),
        "Unexpected masked receipt or source change",
    )
    return item


def replay(item, release):
    require(commitment(release) == item["commitment"], "Unreleased mapping")
    reveal = verified("reveal", release)
    panel, replies = load_export(reveal["request"])
    rebuilt = packets(reveal["request"], reveal["nonce"], panel, replies, sources())
    require(
        rebuilt["receipt"] == item and rebuilt["reveal"] == reveal
        and all(rebuilt[k] == verified(k, item["files"][k]) for k in PHASES),
        "Cannot reproduce masked inputs",
    )
    return panel, replies, reveal["request"]


def create(request, check):
    source = MASKED / "reveal.json"
    if source.exists():
        reveal = parse(source.read_bytes())
        require(reveal["request"] == request, "Cannot replace an existing release")
        nonce = reveal["nonce"]
    else:
        require(not check and not any(MASKED.glob("*.json")), "Incomplete or missing release")
        nonce = secrets.token_hex(32)
    panel, replies = load_export(request)
    payload = packets(request, nonce, panel, replies, sources())
    for name, value in payload.items():
        path = MASKED / f"{name}.json"
        if check:
            require(path.read_bytes() == packed(value), "Packet mismatch")
        else:
            study.write_once(path, packed(value))
    sha = digest(packed(payload["receipt"]))
    item = receipt(sha)
    return {"receipt": sha, "distinct": item["distinct"], "per_pass": item["distinct"] + min(50, item["distinct"])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions-sha", required=True)
    parser.add_argument("--decoded-sha", required=True)
    parser.add_argument("--exporter", required=True)
    parser.add_argument("--exporter-blob", required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    request = {
        "predictions": args.predictions_sha, "decoded": args.decoded_sha,
        "exporter": args.exporter, "blob": args.exporter_blob,
    }
    print(json.dumps(create(request, args.check), sort_keys=True))


if __name__ == "__main__":
    main()
