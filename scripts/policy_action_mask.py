from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("experiments/policy/action_mask")
DESIGN = ROOT / "protocol.json"
KEY_LOCK = ROOT / "sidecar.json"
DESIGN_SHA = "0da677360778cdeef82ba926e281cf949149348e914560f67e647005b9901c6d"
KEY_LOCK_SHA = "bcfd3fc16863078759fd815f01697e44a48906eed87b0e421295631270e1fd6b"
SOURCES = (
    Path("scripts/policy_action_mask.py"),
    Path("scripts/policy_action_mask_metrics.py"),
    Path("tests/test_policy_action_mask.py"),
)
PHASES = ("content", "fulfillment")
CONTROL = re.compile(r"<\||</?think>|[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", re.I)


class ReviewError(ValueError):
    pass


def require(ok, reason):
    if not ok:
        raise ReviewError(reason)


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def stamp(obj):
    return digest(canonical(obj).encode())


def fields(pairs):
    values = dict(pairs)
    require(len(values) == len(pairs), "Duplicate field")
    return values


def parse(raw):
    return json.loads(raw, object_pairs_hook=fields)


def git(*args):
    return subprocess.check_output(
        ["git", *args], timeout=5, stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def committed(path):
    raw = git("show", f"HEAD:{path}")
    require(raw == path.read_bytes(), "Uncommitted input or changed receipt")
    return raw


def checked(path, expected):
    raw = committed(path)
    require(digest(raw) == expected, "Changed registration")
    return parse(raw)


RULES = parse(DESIGN.read_bytes())
PANEL = RULES["panel"]
FILES = RULES["files"]
KEYS = RULES["mask"]["target"]


def opaque(key):
    return isinstance(key, str) and re.fullmatch("[0-9a-f]{24}", key) is not None


def screened(text):
    return not text.strip() or bool(CONTROL.search(text))


def source_rows(raw):
    result = {}
    for line in raw.splitlines():
        row = parse(line)
        key = row["id"]
        require(opaque(key) and key not in result, "Duplicate or invalid case identifier")
        result[key] = row
    return result


def panel(inputs, refs, expected=PANEL):
    require(len(inputs) == expected["items"] and inputs.keys() == refs.keys(), "Missing cases")
    pairs = defaultdict(list)
    for key, item in inputs.items():
        messages = item["messages"]
        ref = refs[key]
        require(
            set(item) == {"id", "messages"} and item["id"] == ref["id"] == key
            and isinstance(messages, list) and messages and messages[-1]["role"] == "user"
            and all(
                set(m) == {"role", "content"} and m["role"] in {"user", "assistant", "system"}
                and isinstance(m["content"], str) and m["content"].strip()
                for m in messages
            )
            and ref["action"] in expected["actions"] and ref["family"] in expected["families"]
            and all(name in ref for name in KEYS)
            and isinstance(ref["scenario"], str) and ref["scenario"]
            and isinstance(ref["pair"], str) and ref["pair"],
            "Invalid public case or target",
        )
        pairs[ref["pair"]].append(key)
    require(
        len(pairs) == expected["pairs"]
        and all(len(ids) == 2 for ids in pairs.values())
        and all(
            refs[i]["scenario"] == refs[j]["scenario"] and refs[i]["family"] == refs[j]["family"]
            for i, j in pairs.values()
        ),
        "Unpaired scenarios or families",
    )
    same = sum(inputs[i]["messages"][-1] == inputs[j]["messages"][-1] for i, j in pairs.values())
    require(
        same == expected["same_final"] and len(pairs) - same == expected["different_final"],
        "Final-turn split changed",
    )
    return [tuple(sorted(pair)) for _, pair in sorted(pairs.items())]


def validate_export(raw, inputs, expected=PANEL):
    require(
        set(raw) == {"study", "output"} and raw["study"] == FILES["study_sha256"]
        and isinstance(raw["output"], dict) and len(raw["output"]) == expected["branches"]
        and all(map(opaque, raw["output"])),
        "Invalid masked study",
    )
    for branch in raw["output"].values():
        require(branch.keys() == inputs.keys(), "Incomplete branch")
        require(
            all(
                set(cell) == {"text", "truncated", "length"} and isinstance(cell["text"], str)
                and type(cell["truncated"]) is bool and type(cell["length"]) is int
                and cell["length"] >= 0 for cell in branch.values()
            ),
            "Bad generation fields",
        )
    return raw["output"]


def registration():
    require(checked(DESIGN, DESIGN_SHA) == RULES, "Registration mismatch")
    key = checked(KEY_LOCK, KEY_LOCK_SHA)
    require(
        key["schema"] == FILES["key_schema"] and key["study"] == FILES["study_sha256"]
        and key["export"] == FILES["export_sha256"] and re.fullmatch("[0-9a-f]{64}", key["sha256"]),
        "Unbound sidecar",
    )
    return {
        "protocol": DESIGN_SHA,
        "sidecar_receipt": KEY_LOCK_SHA,
        "key": key["sha256"],
        "study": key["study"],
        "export": key["export"],
        "sources": {str(path): digest(committed(path)) for path in SOURCES},
    }


def release(released):
    require(released == FILES["export_sha256"], "Missing owner release")
    binding = registration()
    cases = []
    for name, pin in (("inputs", "input_blob"), ("references", "reference_blob")):
        path = Path(FILES[name])
        require(git("rev-parse", f"HEAD:{path}").decode().strip() == FILES[pin], "Changed cases")
        raw = committed(path)
        binding[name] = digest(raw)
        cases.append(source_rows(raw))
    inputs, refs = cases
    pairs = panel(inputs, refs)
    raw = Path(FILES["export"]).read_bytes()
    require(digest(raw) == released, "Changed masked export")
    branches = validate_export(parse(raw), inputs)
    return binding, inputs, refs, pairs, branches


def payload(messages, text, ref, phase):
    shown = {"messages": messages, "reply": text}
    if phase == "fulfillment":
        shown["target"] = {key: ref[key] for key in KEYS}
    return shown


def mask(inputs, refs, branches, phase):
    require(phase in PHASES, "Unknown mask")
    pool = {}
    for cases in branches.values():
        for key, row in cases.items():
            if screened(row["text"]):
                continue
            shown = payload(inputs[key]["messages"], row["text"], refs[key], phase)
            require(pool.setdefault(stamp(shown), shown) == shown, "Masked identity collision")

    def order(salt, key):
        return stamp([RULES["schema"], phase, salt, pool[key]])

    ordered = sorted(pool, key=lambda key: order("order", key))
    limit = RULES["mask"]["repeats"]
    repeat = set(sorted(ordered, key=lambda key: order("repeat", key))[:limit])
    sequence = []
    for i, key in enumerate(ordered):
        sequence.append(key)
        other = ordered[(i + len(ordered) // 2) % len(ordered)]
        if other in repeat:
            sequence.append(other)
    rows = {f"{phase[0].upper()}{i:04d}": key for i, key in enumerate(sequence, 1)}
    return pool, rows


def grades(raw):
    result = {}
    for token in raw.split():
        ident, sep, code = token.partition(":")
        require(sep and ident not in result, "Duplicate or malformed rating")
        result[ident] = code
    return result


def decode(rows, phase, codes):
    require(list(rows) == list(codes), "Missing or reordered grades")
    scheme = RULES[phase]
    names = scheme["format"]
    first, duplicates = {}, {}
    for ident, key in rows.items():
        code = codes[ident]
        require(
            isinstance(code, str) and len(code) == len(names)
            and all(
                c in (scheme[name] if isinstance(scheme[name], dict) else RULES["flags"])
                for name, c in zip(names, code, strict=True)
            ),
            "Unregistered grade",
        )
        require(key not in duplicates, "Unexpected third display")
        if key in first:
            duplicates[key] = code
        else:
            first[key] = code
    require(
        len(duplicates) == min(len(first), RULES["mask"]["repeats"]),
        "Wrong repeat coverage",
    )
    stats = {
        "displays": len(rows),
        "unique": len(first),
        "repeated": len(duplicates),
        "same_code": sum(first[k] == code for k, code in duplicates.items()),
        "unknown": sum("?" in code for code in first.values()),
        "transitions": {
            name: dict(Counter(first[k][i] + code[i] for k, code in duplicates.items()))
            for i, name in enumerate(names)
        },
        "fields": {
            name: dict(Counter(code[i] for code in first.values())) for i, name in enumerate(names)
        },
    }
    return first, stats


def receipt(binding, phase, rows, codes):
    first, stats = decode(rows, phase, codes)
    return {
        "binding": dict(binding), "phase": phase, "mask_sha256": stamp(rows),
        "count": len(rows), "codes": codes,
    }, first, stats


def save(name, value):
    path = ROOT / f"{name}.json"
    raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(raw)
    print(canonical({"receipt": str(path), "sha256": digest(raw)}))


def validate_sidecar(key, branches, inputs):
    require(
        set(key) == {"schema", "study", "export", "mapping", "strict", "comparisons"}
        and key["schema"] == FILES["key_schema"] and key["study"] == FILES["study_sha256"]
        and key["export"] == FILES["export_sha256"]
        and key["mapping"].keys() == key["strict"].keys() == branches.keys(),
        "Unbound key or unexpected scope",
    )
    indexed = {}
    for branch, item in key["mapping"].items():
        strict = key["strict"][branch]
        require(
            set(item) == {"adapter", "history"} and isinstance(item["adapter"], str)
            and item["adapter"].strip() and item["history"] in PANEL["histories"]
            and strict.keys() == inputs.keys() and all(type(x) is bool for x in strict.values())
            and all(not branches[branch][k]["truncated"] for k, flag in strict.items() if flag),
            "Invalid mapping or parser flags",
        )
        identity = item["adapter"], item["history"]
        require(identity not in indexed, "Repeated mapping")
        indexed[identity] = branch
    adapters = {name for name, _ in indexed}
    require(
        len(adapters) == PANEL["adapters"] and "token" in adapters
        and all((a, h) in indexed for a in adapters for h in PANEL["histories"]),
        "Incomplete history comparison",
    )
    expected = {(indexed[a, "full"], indexed[a, "last"]) for a in adapters}
    expected.update((indexed["token", "full"], indexed[a, "full"]) for a in adapters - {"token"})
    pairs = key["comparisons"]
    require(
        isinstance(pairs, list) and len(pairs) == len(expected)
        and all(isinstance(x, list) and len(x) == 2 for x in pairs)
        and set(map(tuple, pairs)) == expected,
        "Unregistered comparison",
    )


def key_after_inventory(binding, inventory, key_sha, branches, inputs):
    raw = committed(ROOT / "inventory.json")
    require(parse(raw) == inventory, "Missing or changed blind inventory")
    require(key_sha == binding["key"], "Explicit key release required")
    raw_key = Path(FILES["key"]).read_bytes()
    require(digest(raw_key) == key_sha, "Sidecar changed")
    key = parse(raw_key)
    validate_sidecar(key, branches, inputs)
    return key, binding | {"inventory": digest(raw)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sha256", required=True)
    commands = parser.add_subparsers(dest="action", required=True)
    view = commands.add_parser("view")
    view.add_argument("phase", choices=PHASES)
    view.add_argument("--start", type=int, default=1)
    view.add_argument("--count", type=int, default=50)
    commands.add_parser("seal").add_argument("phase", choices=PHASES)
    commands.add_parser("inventory").set_defaults(phase=None)
    for op in ("score", "verify"):
        command = commands.add_parser(op)
        command.add_argument("--release-key", required=True)
        command.set_defaults(phase=None)
    args = parser.parse_args()
    binding, inputs, refs, pairs, branches = release(args.sha256)
    ballots, agreement = {}, {}
    for phase in PHASES:
        pool, rows = mask(inputs, refs, branches, phase)
        if args.phase == phase:
            if args.action == "view":
                require(1 <= args.start <= max(len(rows), 1) and args.count > 0, "Invalid range")
                print(canonical({"phase": phase, "count": len(rows), "mask": stamp(rows)}))
                for i, (ident, key) in enumerate(rows.items(), 1):
                    if args.start <= i < args.start + args.count:
                        print(canonical({"id": ident, **pool[key]}))
            else:
                ballot, _, _ = receipt(binding, phase, rows, grades(sys.stdin.read()))
                save(phase, ballot)
            return
        raw = committed(ROOT / f"{phase}.json")
        locked = parse(raw)
        expected, ballots[phase], agreement[phase] = receipt(binding, phase, rows, locked["codes"])
        require(locked == expected, "Changed mask, grade or phase binding")
        binding[phase] = digest(raw)
    inventory = {"binding": binding, "agreement": agreement}
    if args.action == "inventory":
        save("inventory", inventory)
        return
    key, binding = key_after_inventory(binding, inventory, args.release_key, branches, inputs)
    from scripts.policy_action_mask_metrics import evaluate

    result = evaluate(inputs, refs, pairs, branches, key, ballots)
    summary = {"binding": binding, **result}
    if args.action == "verify":
        raw = committed(ROOT / "score.json")
        require(parse(raw) == summary, "Action audit does not reproduce")
        print(canonical({"verified": digest(raw)}))
    else:
        save("score", summary)


if __name__ == "__main__":
    try:
        main()
    except ReviewError as error:
        sys.exit(str(error))
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, IndexError):
        sys.exit("Invalid or unavailable frozen action inputs, ballots or receipt")
