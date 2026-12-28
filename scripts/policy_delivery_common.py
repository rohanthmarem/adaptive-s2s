import re
from collections import Counter
from pathlib import Path

from scripts.policy_reply_audit import committed, git
from scripts.policy_reply_mask import canonical, fingerprint, parse, require, sha

DIRECTORY = Path("experiments/policy/delivery")
PROTOCOL = DIRECTORY / "protocol.json"
RULES = parse(PROTOCOL.read_bytes())
DESIGN = Path(RULES["upstream"])
PLAN = parse(DESIGN.read_bytes())
ROOT = Path(RULES["release"]["root"])
ARMS = tuple(RULES["conditions"])
WIDE = ARMS[0]
LABELS = tuple(RULES["affect"]["format"])
PHASES = ("wording", "content", "affect")
FILES = ("wording", "replies", "linkage")
SOURCES = (PROTOCOL,) + tuple(
    Path("scripts") / f"policy_delivery{suffix}.py"
    for suffix in ("", "_common", "_export", "_score")
)
CHECKS = (
    "scripts/v6_delivery_metrics.py",
    "scripts/v6_delivery_score.py",
    "scripts/v6_translate_metrics.py",
)


def digest(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) is not None


def registration():
    pins = RULES["public_source_blobs"]
    paths = [*pins, *map(str, SOURCES)]
    head = git("rev-parse", *(f"HEAD:{p}" for p in paths)).decode().splitlines()
    local = git("hash-object", "--no-filters", "--", *paths).decode().splitlines()
    require(
        len(head) == len(paths) and head == local and head[:len(pins)] == list(pins.values()),
        "Changed or uncommitted source",
    )
    require(
        list(LABELS) == PLAN["table"]["posterior_order"]
        and set(ARMS) <= set(PLAN["secondary"]["arm"])
        and set(ARMS) == set(RULES["conditioning"])
        and list(ARMS[:2]) == PLAN["primary"]["comparison"]
        and len(set(ARMS)) == 8
        and RULES["inclusion"]["pairs"] == PLAN["primary"]["denominator"]
        and RULES["inclusion"]["families"] == PLAN["primary"]["expected_clusters"]
        and RULES["scoring"]["inference"]["draws"] == PLAN["primary"]["bootstrap"]
        and RULES["scoring"]["inference"]["seed"] == PLAN["primary"]["seed"]
        and RULES["inclusion"]["tokens"] == PLAN["table"]["tokens"]
        and RULES["inclusion"]["decode_limit"] == PLAN["decoding"]["max_new_tokens"],
        "Changed study design",
    )
    return {
        "schema": RULES["schema"],
        "design": sha(DESIGN.read_bytes()),
        "sources": {str(path): sha(path.read_bytes()) for path in SOURCES},
    }


def receipt(name):
    return DESIGN.with_name(f"delivery_{name}.json")


def locks(test_sha):
    require(digest(test_sha), "Owner release of committed delivery test required")
    evidence = registration()
    raw = committed(receipt("test"))
    require(sha(raw) == test_sha, "Unreleased test")
    names = RULES["release"]["required"]
    digests = {name: sha(committed(receipt(name))) for name in names}
    test = parse(raw)
    require(
        test["design"] == evidence["design"]
        and test["locks"] == {k: digests[k] for k in ("predictions", "requested", "posteriors")}
        and test["code"] == {name: sha(committed(Path(name))) for name in CHECKS}
        and set(test["arms"]) == set(PLAN["secondary"]["arm"])
        and test["families"] == RULES["inclusion"]["families"],
        "Changed test dependencies",
    )
    for phase in ("predictions", "requested"):
        record = parse(committed(receipt(phase)))
        required = {"tables", "language", "posteriors"}
        if phase == "requested":
            required.add("predictions")
        require(
            record["phase"] == phase
            and record["design_hash"] == record["design"] == evidence["design"]
            and record["locks"] == {k: digests[k] for k in required}
            and record["rows"] == RULES["inclusion"]["recordings"],
            "Unbound response ledger",
        )
    return evidence | {"locks": digests}


def read_manifest(manifest_sha):
    require(digest(manifest_sha), "Released manifest SHA256 required")
    raw = (ROOT / "manifest.json").read_bytes()
    require(sha(raw) == manifest_sha, "Changed release")
    manifest = parse(raw)
    files = manifest["files"]
    evidence = manifest["evidence"]
    require(
        set(manifest) == {"files", "evidence"}
        and set(files) == set(FILES)
        and all(map(digest, files.values()))
        and set(evidence["locks"]) == set(RULES["release"]["required"])
        and all(map(digest, evidence["locks"].values()))
        and evidence == registration() | {"locks": evidence["locks"]},
        "Unbound release",
    )
    return files, evidence


def projection(name, files):
    raw = (ROOT / f"{name}.json").read_bytes()
    require(sha(raw) == files[name], "Changed projection")
    return parse(raw)


def read_release(manifest_sha):
    files, evidence = read_manifest(manifest_sha)
    items = {"wording": projection("wording", files)}
    return items, {"release": manifest_sha, "evidence": evidence, "files": files}


def read_replies(binding):
    require("wording" in binding, "Missing wording lock")
    return projection("replies", binding["files"])


def read_linkage(binding):
    evidence = binding["evidence"]
    require(
        all(name in binding for name in PHASES)
        and evidence == locks(evidence["locks"]["test"]),
        "Changed upstream records",
    )
    return projection("linkage", binding["files"])


def visible(items, phase):
    words = items["wording"]
    require(
        isinstance(words, list)
        and all(isinstance(s, str) and s.strip() for s in words)
        and len(set(words)) == len(words),
        "Invalid user wordings",
    )
    if phase == "wording":
        return words
    values = items["replies"]
    require(
        isinstance(values, list)
        and all(
            isinstance(key, list)
            and len(key) == 2
            and key[0] in words
            and isinstance(key[1], str)
            and key[1].strip()
            for key in values
        ),
        "Invalid visible replies",
    )
    keys = [tuple(pair) for pair in values]
    require(len(set(keys)) == len(keys), "Duplicate visible key")
    return keys


def mask(items, phase):
    require(phase in PHASES, "Unknown ballot phase")

    def order(salt, key):
        return fingerprint([RULES["schema"], phase, salt, key])

    keys = sorted(visible(items, phase), key=lambda key: order("order", key))
    ordered = []
    if phase == "wording":
        ordered = keys
    else:
        repeats = RULES["mask"]["repeats"]
        selected = set(sorted(keys, key=lambda key: order("repeat", key))[:repeats])
        for i, key in enumerate(keys):
            ordered.append(key)
            other = keys[(i + len(keys) // 2) % len(keys)]
            if other in selected:
                ordered.append(other)
    return {f"{phase[0].upper()}{i:04d}": key for i, key in enumerate(ordered, 1)}


def display(phase, ident, key):
    if phase == "wording":
        return {"id": ident, "text": key}
    return {"id": ident, "text": key[0], "reply": key[1]}


def valid_code(phase, code):
    fields = RULES[phase]["format"]
    if not isinstance(code, str) or len(code) != len(fields):
        return False
    if phase == "affect":
        return set(code) <= RULES[phase]["codes"].keys() and set(code) != {"T"}
    return all(c in RULES[phase][field] for field, c in zip(fields, code, strict=True))


def unmask(rows, phase, codes):
    require(list(rows) == list(codes), "Incomplete or reordered ballot")
    grades, repeats = {}, []
    for ident, key in rows.items():
        code = codes[ident]
        require(valid_code(phase, code), "Invalid ballot field")
        digest_id = fingerprint(key)
        if digest_id in grades:
            repeats.append((grades[digest_id], code))
        else:
            grades[digest_id] = code
    expected = 0 if phase == "wording" else min(RULES["mask"]["repeats"], len(grades))
    require(len(repeats) == expected, "Incorrect repeat coverage")
    agreement = {
        name: dict(Counter(x[i] + y[i] for x, y in repeats))
        for i, name in enumerate(RULES[phase]["format"])
    }
    return grades, {
        "displays": len(rows),
        "unique": len(grades),
        "unknown": sum("?" in code for code in grades.values()),
        "repeated": len(repeats),
        "same_code": sum(a == b for a, b in repeats),
        "field_transitions": agreement,
    }


def encode(value):
    return (canonical(value) + "\n").encode()
