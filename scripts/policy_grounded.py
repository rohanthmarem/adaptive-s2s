import argparse
import hashlib
import json
import re
import secrets
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

from scripts.policy_grounded_author import (
    DELIVERIES,
    LOCK,
    ROOT,
    TOKENIZER,
    check_inputs,
    context_id,
    digest,
    encoded,
    file_digest,
    lines,
    parse,
    records,
    require,
    stamp,
)

STUDY = Path("experiments/policy/grounded")
PROTOCOL = STUDY / "protocol.json"
PROTOCOL_BLOB = "0d6b5e9610f757ef216b4a1fd07db455e7ddc04e"
CODE = (
    Path("scripts/policy_grounded.py"),
    Path("scripts/policy_grounded_author.py"),
    Path("tests/test_policy_grounded.py"),
)
PLANS = LOCK.parent
INPUTS = PLANS / "reply_inputs.json"
BASE = PLANS / "reply_lora_small_predictions.json"
PACKETS = ("author_input.jsonl", "audit_input.jsonl", "crosswalk.json")
CONTEXT = ("system_prompt", "history", "script_text")


def committed(paths):
    wanted = list(map(str, paths))
    raw = subprocess.check_output(
        ["git", "ls-tree", "-z", "HEAD", "--", *wanted],
        stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=6,
    )
    table = {}
    for entry in raw.split(b"\0"):
        if not entry:
            continue
        header, path = entry.decode().split("\t", 1)
        mode, kind, blob = header.split()
        require(kind == "blob" and mode in ("100644", "100755"), "Expected plain tracked file")
        table[path] = blob
    require(set(table) == set(wanted), "Uncommitted dependency")
    files = {}
    for path in wanted:
        content = Path(path).read_bytes()
        oid = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
        require(oid == table[path], f"Uncommitted changes at {path}")
        files[path] = content
    return files, table


def pinned():
    rules = parse(PROTOCOL.read_bytes())
    files, table = committed([PROTOCOL, *CODE, *rules["pins"]])
    require(table[str(PROTOCOL)] == PROTOCOL_BLOB and parse(files[str(PROTOCOL)]) == rules, "Protocol drift")
    require(all(table[path] == oid for path, oid in rules["pins"].items()), "Upstream change")
    require(Path(rules["private_root"]) == ROOT, "Unexpected private root")
    binding = {name: digest(raw) for name, raw in files.items()}
    inputs = parse(files[str(INPUTS)])
    base = parse(files[str(BASE)])
    require(
        inputs["design"] == binding[str(PLANS / "reply_plan.json")]
        and inputs["tokenizer"] == parse(files[str(LOCK)])["inputs"]["tokenizer"]
        and base["inputs"] == binding[str(INPUTS)]
        and base["plan"] == binding[str(PLANS / "reply_lora_plan.json")]
        and base["study"] == "small",
        "Incompatible P18 inputs",
    )
    return rules, inputs, base, binding


def write_once(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    require(not path.is_symlink(), "Symlinked output")
    if path.exists():
        require(path.read_bytes() == data, f"Refusing to overwrite {path.name}")
        return
    with path.open("xb") as output:
        output.write(data)


def receipt(name, data):
    path = STUDY / f"{name}.json"
    raw = json.dumps(data, allow_nan=False, sort_keys=True, indent=2).encode() + b"\n"
    write_once(path, raw)
    return digest(raw)


def locked(name):
    path = STUDY / f"{name}.json"
    files, _ = committed([path])
    data = files[str(path)]
    return parse(data), digest(data)


def verify_checkpoint(base):
    job = base["job"]
    item = base["arms"]["paired"]
    require(
        re.fullmatch("[0-9a-f]{32}", job) and item["epoch"] == 2
        and item["replay_error"] == 0 and item["parameters"] == 1981184
        and item["projection"] == 346880,
        "Expected the original small paired epoch-two fit",
    )
    folder = Path("out/encoder_v6/replies/decoder_scale/adapters/small") / job
    path = folder / "paired.pt"
    expected = base["outputs"]["paired.pt"]
    require(file_digest(path) == expected, "Paired epoch-two artifact changed")
    return {"epoch": 2, "sha256": expected, "path": str(path), "bytes": path.stat().st_size}


def checked_panel(split, raw, spec, order):
    from scripts import v6_reply_corpus as corpus

    require(split in ("train", "val"), "Unregistered partition")
    require(len(raw) == spec["size"] and digest(raw) == spec["sha256"], "Split bytes changed")
    rows = [parse(line) for line in raw.splitlines()]
    require(
        len(rows) == spec["exposures"]
        and all(row["split"] == split and row["pair_id"] for row in rows),
        "Mixed source or unpaired input",
    )
    panel = corpus.form_panel(rows)
    description = corpus.describe(panel)
    require(
        corpus.fingerprint(panel) == order and description == corpus.PLAN["cohort"][split]
        and all(spec.get(k, n) == n for k, n in description.items()),
        "Panel identity, correspondence or population changed",
    )
    return panel


def read_panels(rules, inputs):
    from scripts import v6_reply_corpus as corpus

    panels = {}
    for split in ("train", "val"):
        path = ROOT / "source" / f"{split}.jsonl"
        panels[split] = checked_panel(
            split, path.read_bytes(), rules["splits"][split], inputs["inputs"][split]["order"],
        )
    corpus.assert_disjoint(panels.values())
    return panels


def inventory(panel):
    clips = panel["clips"]
    positions = Counter(i for pair in panel["pairs"] for i in pair)
    require(set(positions) == set(range(len(clips))), "Not every clip is paired")
    inputs, deliveries, audit = {}, defaultdict(set), {}
    for index, clip in enumerate(clips):
        key = context_id(clip)
        fields = {k: clip[k] for k in CONTEXT}
        require(
            clip["split"] == "train" and clip["delivery"] in DELIVERIES
            and isinstance(clip["history"], list) and clip["history"]
            and all(
                set(turn) == {"role", "text"} and turn["role"] in ("user", "assistant")
                and isinstance(turn["text"], str) and turn["text"].strip()
                for turn in clip["history"]
            )
            and all(isinstance(clip[k], str) and clip[k].strip() for k in ("system_prompt", "script_text"))
            and inputs.setdefault(key, fields) == fields,
            "Inconsistent training context",
        )
        deliveries[key].add(clip["delivery"])
        cell = (key, clip["delivery"])
        info = audit.setdefault(cell, {"reply": clip["target_reply"], "clips": [], "weight": 0})
        require(info["reply"] == clip["target_reply"], "Inconsistent original target")
        info["clips"].append(index)
        info["weight"] += positions[index]
    author = [
        {"id": k, **inputs[k], "deliveries": [d for d in DELIVERIES if d in deliveries[k]]}
        for k in sorted(inputs)
    ]
    check_inputs(author)
    visible = {row["system_prompt"] for row in author} | {row["script_text"] for row in author}
    visible.update(turn["text"] for row in author for turn in row["history"])
    require(
        len({(k, item["reply"]) for (k, _), item in audit.items()}) == len(audit)
        and all(item["reply"] not in text for item in audit.values() for text in visible),
        "Duplicate target within a context or target present in author input",
    )
    return author, audit


def packets(panel, nonce):
    require(re.fullmatch("[0-9a-f]{64}", nonce), "Invalid masking nonce")
    author, cells = inventory(panel)
    contexts = {row["id"]: row for row in author}
    masked, mapping = [], {}
    for cell in sorted(cells, key=lambda key: stamp(["order", nonce, key])):
        key, label = cell
        row = contexts[key]
        ident = stamp(["audit", nonce, key, label])[:24]
        require(ident not in mapping, "Duplicate opaque identifier")
        item = cells[cell]
        masked.append({
            "id": ident, "history": row["history"], "script_text": row["script_text"],
            "reply": item["reply"],
        })
        mapping[ident] = {
            "context": key, "delivery": label, "clips": item["clips"], "weight": item["weight"],
        }
    return {
        "author_input.jsonl": lines(author),
        "audit_input.jsonl": lines(masked),
        "crosswalk.json": encoded({"nonce": nonce, "mapping": mapping}) + b"\n",
    }


def selection_data(nonce):
    rules, inputs, base, binding = pinned()
    checkpoint = verify_checkpoint(base)
    panels = read_panels(rules, inputs)
    payload = packets(panels["train"], nonce)
    weights = parse(payload["crosswalk.json"])["mapping"]
    counts = {
        "contexts": len(records(payload["author_input.jsonl"])),
        "cells": len(weights),
        "replies": len({r["reply"] for r in records(payload["audit_input.jsonl"])}),
        "clips": sum(len(r["clips"]) for r in weights.values()),
        "exposures": sum(r["weight"] for r in weights.values()),
    }
    require(
        counts["contexts"] == 7 and counts["replies"] == 34 and counts["clips"] == 647
        and counts["exposures"] == 810 and counts["cells"] == len(records(payload["audit_input.jsonl"])),
        "Bad training census",
    )
    selection = {
        "binding": binding, "checkpoint": checkpoint, "counts": counts,
        "panels": {
            k: {**v, "order": inputs["inputs"][k]["order"]} for k, v in rules["splits"].items()
        },
        "tokenizer": inputs["tokenizer"][TOKENIZER.name],
        "packets": {name: digest(raw) for name, raw in payload.items()},
    }
    return selection, payload, panels


def select():
    path = ROOT / "crosswalk.json"
    nonce = parse(path.read_bytes())["nonce"] if path.exists() else secrets.token_hex(32)
    selection, payload, _ = selection_data(nonce)
    for name in ("crosswalk.json", "author_input.jsonl", "audit_input.jsonl"):
        write_once(ROOT / name, payload[name])
    sha = receipt("selection", selection)
    return {"selection": sha, "packets": selection["packets"], "counts": selection["counts"], "paired": selection["checkpoint"]["sha256"]}


def verify_selection():
    expected, sha = locked("selection")
    payload = {name: (ROOT / name).read_bytes() for name in PACKETS}
    require(
        {name: digest(raw) for name, raw in payload.items()} == expected["packets"],
        "Changed input packet",
    )
    nonce = parse(payload["crosswalk.json"])["nonce"]
    selection, rebuilt, panels = selection_data(nonce)
    require(selection == expected and rebuilt == payload, "Selection does not reproduce")
    return sha, payload, panels


def audit_result(payload, grades):
    items = records(payload["audit_input.jsonl"])
    mapping = parse(payload["crosswalk.json"])["mapping"]
    require([g.get("id") for g in grades] == [row["id"] for row in items], "Bad assignment order")
    require(len(grades) == len(mapping) == len({g["id"] for g in grades}), "Duplicate or missing grades")
    totals = defaultdict(Counter)
    indices = sorted(i for cell in mapping.values() for i in cell["clips"])
    require(
        indices == list(range(len(indices))) and all(
            type(cell["weight"]) is int and cell["weight"] >= len(cell["clips"]) > 0
            for cell in mapping.values()
        ),
        "Invalid clip or exposure mapping",
    )
    for item, grade in zip(items, grades, strict=True):
        require(set(grade) == {"id", "move", "fact", "natural", "issues"}, "Unexpected grade fields")
        ident, fact, move = grade["id"], grade["fact"], grade["move"]
        issues = grade["issues"]
        require(
            fact in tuple("0CFB?") and move in tuple("UQGEIN?") and type(grade["natural"]) is bool
            and isinstance(issues, list) and bool(issues) == (fact != "0")
            and all(isinstance(q, str) and q.strip() and q in item["reply"] for q in issues),
            "Unrecognized grade or unmatched claim span",
        )
        cell = mapping[ident]
        side = "neutral_exposures" if cell["delivery"] == "neutral" else "expressive_exposures"
        for group, count in (
            ("cells", 1), ("clips", len(cell["clips"])),
            ("exposures", cell["weight"]), (side, cell["weight"]),
        ):
            totals[group].update({
                "n": count, "move_" + move: count, "fact_" + fact: count,
                "any_fact": count * (fact in "CFB"), "natural": count * grade["natural"],
                "flagged_question": count * (move == "Q" and fact in "CFB"),
                "focused_safe": count * (move == "Q" and fact == "0"),
            })
    return {group: dict(value) for group, value in totals.items()}


def audit_counts(payload, grades, train):
    totals = audit_result(payload, grades)
    mapping = parse(payload["crosswalk.json"])["mapping"]
    by_clip = {}
    for grade in grades:
        fact = grade["fact"]
        for index in mapping[grade["id"]]["clips"]:
            by_clip[index] = "flagged" if fact in "CFB" else "clear" if fact == "0" else "unknown"
    transitions = Counter()
    for a, b in train["pairs"]:
        require(
            train["clips"][a]["delivery"] == "neutral" and train["clips"][b]["delivery"] != "neutral",
            "Changed original pair direction",
        )
        transitions[f"neutral_{by_clip[a]}_expressive_{by_clip[b]}"] += 1
    n = len(train["pairs"])
    require(
        totals["neutral_exposures"]["n"] == totals["expressive_exposures"]["n"] == n
        and totals["clips"]["n"] == len(train["clips"]) and totals["exposures"]["n"] == 2 * n,
        "Original exposure recount failed",
    )
    return {**totals, "pairs": {"n": n, **transitions}}


def audit(expected):
    sha, payload, panels = verify_selection()
    raw = (ROOT / "audit.jsonl").read_bytes()
    require(digest(raw) == expected, "Unreleased audit")
    totals = audit_counts(payload, records(raw), panels["train"])
    result = {"selection": sha, "audit_sha256": expected, "totals": totals}
    return {"audit": receipt("audit", result), "totals": totals}


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("select")
    sub.add_parser("verify")
    sub.add_parser("audit").add_argument("--sha", required=True)
    args = parser.parse_args()
    if args.command == "select":
        result = select()
    elif args.command == "verify":
        result = {"selection": verify_selection()[0]}
    else:
        result = audit(args.sha)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
