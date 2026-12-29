import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/encoder_v6/echo_source_plan.json"
SOURCE = ROOT / "out/encoder_v6/echo/data_human/script_info_human.json"
OUTPUT = PLAN.with_name("echo_source.json")
ROLES = ("target", "neutral", "alternative")
FIELD_WORDS = frozenset(
    """
    actor actors age alternative alternatives answer answers asr assistant attribute
    attributes audio audios background case category channel code condition content
    context cue data description dialog dialogue dimension duration emotion environment
    feature features file filename files gender generated ground gt human id ids index
    info information input inputs intent key label labels language level list metadata
    mode multi name neutral number original output outputs path paths profile prompt
    query question recording ref reference references refs replies reply response
    responses role scenario script scripts sentence situation sound speaker speakers
    speech spoken style synthesis system tag target text texts topic transcript
    transcription truth tts type user utterance variant version voice wav
    """.split()
)


def unique_object(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("Duplicate field")
    return result


def finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Nonfinite number")
    return number


def parse(raw):
    try:
        return json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=unique_object,
            parse_constant=finite,
            parse_float=finite,
        )
    except (ValueError, RecursionError):
        raise ValueError("Malformed JSON document") from None


def decode(raw, release):
    if (
        len(raw) != release["bytes"]
        or hashlib.sha256(raw).hexdigest() != release["sha256"]
        or hashlib.sha1(b"blob %d\0" % len(raw) + raw, usedforsecurity=False).hexdigest()
        != release["git_blob"]
    ):
        raise ValueError("Source integrity check failed")
    return parse(raw)


def field_name(key):
    parts = key.split("_")
    if len(parts) <= 6 and all(word in FIELD_WORDS for word in parts):
        return key
    return "*"


def describe(rows):
    fields = {}
    kinds = {
        str: "string",
        int: "integer",
        float: "number",
        bool: "boolean",
        type(None): "null",
        list: "array",
        dict: "object",
    }

    def visit(value, path, seen, depth):
        if depth > 16 or len(fields) > 1024:
            raise ValueError("Unexpected schema complexity")
        item = fields.setdefault(path, {"cases": 0, "types": Counter()})
        if path not in seen:
            seen.add(path)
            item["cases"] += 1
        item["types"][kinds[type(value)]] += 1
        if isinstance(value, list):
            item.setdefault("array_lengths", Counter())[str(len(value))] += 1
            for child in value:
                visit(child, path + "[]", seen, depth + 1)
        elif isinstance(value, dict):
            for key, child in value.items():
                visit(child, path + "." + field_name(key), seen, depth + 1)
        elif isinstance(value, str):
            item["nonblank"] = item.get("nonblank", 0) + bool(value.strip())

    for row in rows:
        seen = set()
        for key, value in row.items():
            visit(value, field_name(key), seen, 1)
    return fields


def audio_reference(row, role):
    info = row.get(f"{role}_audio_info")
    if not isinstance(info, dict):
        return None
    name = info.get(f"{role}_input_audio_file")
    if (
        not isinstance(name, str)
        or not name.isprintable()
        or re.search(r"[:\\?#]", name)
        or any(part.strip() in ("", ".", "..") for part in name.split("/"))
    ):
        return None
    return name


def inspect(rows):
    if not isinstance(rows, list) or not rows or not all(isinstance(row, dict) for row in rows):
        raise ValueError("Expected an array of cases")
    case_ids = []
    owners = defaultdict(set)
    role_sets = Counter()
    by_role = {role: Counter() for role in ROLES}
    pairs = {
        pair: {"both": 0, "same_path": 0, "same_first_directory": 0}
        for pair in combinations(ROLES, 2)
    }
    for index, row in enumerate(rows):
        case_id = row.get("case_id")
        if type(case_id) is int or (isinstance(case_id, str) and case_id.strip()):
            case_ids.append(case_id)
        links = {}
        for role in ROLES:
            name = audio_reference(row, role)
            if name is not None:
                links[role] = name
                by_role[role][name] += 1
                owners[name].add(index)
        role_sets["+".join(links) or "none"] += 1
        for (left, right), counts in pairs.items():
            if left in links and right in links:
                a, b = links[left], links[right]
                counts["both"] += 1
                counts["same_path"] += a == b
                counts["same_first_directory"] += (
                    "/" in a and "/" in b and a.partition("/")[0] == b.partition("/")[0]
                )
    return {
        "cases": len(rows),
        "case_ids": {"valid": len(case_ids), "distinct": len(set(case_ids))},
        "schema": describe(rows),
        "role_sets": role_sets,
        "role_pairs": {"+".join(pair): counts for pair, counts in pairs.items()},
        "audio_references": {
            role: {"usable": paths.total(), "distinct": len(paths)}
            for role, paths in by_role.items()
        },
        "paths_shared_across_cases": sum(len(group) > 1 for group in owners.values()),
        "audio_verified": False,
        "actor_verified": False,
        "reply_mapping_verified": False,
    }


def summary():
    registration = PLAN.read_bytes()
    release = parse(registration)["release"]
    if SOURCE.resolve() != SOURCE or not SOURCE.is_file():
        raise ValueError("Expected local regular metadata file")
    with SOURCE.open("rb") as stream:
        rows = decode(stream.read(release["bytes"] + 1), release)
    return {
        "stage": "schema_only",
        "plan_sha256": hashlib.sha256(registration).hexdigest(),
        "reader_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_sha256": release["sha256"],
        **inspect(rows),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    facts = summary()
    expected = (json.dumps(facts, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if args.verify:
        if OUTPUT.is_symlink() or not OUTPUT.is_file() or OUTPUT.read_bytes() != expected:
            raise ValueError("Changed EchoMind inventory")
    else:
        with OUTPUT.open("xb") as stream:
            stream.write(expected)
    print(json.dumps({"stage": facts["stage"], "cases": facts["cases"], "verify": args.verify}))


if __name__ == "__main__":
    main()
