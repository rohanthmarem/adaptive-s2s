import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

from scripts import v6_echo_source as source


PLAN = source.PLAN.with_name("echo_mapping_plan.json")
OUTPUT = PLAN.with_name("echo_mapping.json")
ROLES = source.ROLES
SUPPORTED = ("happy", "sad", "angry")
EMOTIONS = (*SUPPORTED, "surprise", "fear", "disgust")
GENDERS = ("male", "female")
TAXONOMY = {
    **{f"{emotion}-toned expressive voice": emotion for emotion in EMOTIONS},
    **{name: "gender" for name in GENDERS},
    **{name: "age" for name in ("child", "adult", "elderly")},
    "fast speaking pace": "fast",
    "slow speaking pace": "slow",
}
MARKERS = {
    "utterance": "utterance utterances sentence sentences transcription transcript asr wording words",
    "lexical": "verbal language lexical linguistic",
    "nonlexical": "non nonverbal nonlexical paralinguistic paralingual",
    "history": "history previous prior dialogue dialog context conversation",
    "user": "user speaker human caller question query",
    "input": "input source prompt",
    "content": "content text script linguistic semantic",
    "attribute": "attribute cue style emotion paralinguistic paralingual voice spoken trait feature",
    "recording": "audio recording wav speech sound",
    "identity": "actor identity gender name id",
    "reply": "response answer assistant reply output",
    "synthesis": "tts synthesis synthesized synthetic",
    "target": "target",
    "neutral": "neutral",
    "alternative": "alternative alternate alt",
}


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def read_release(release):
    if source.SOURCE.resolve() != source.SOURCE or not source.SOURCE.is_file():
        raise ValueError("Expected a regular local release file")
    with source.SOURCE.open("rb") as stream:
        return source.decode(stream.read(release["bytes"] + 1), release)


def verified_rows(plan):
    lock = plan["stage_a"]
    reader = Path(source.__file__).read_bytes()
    design = source.PLAN.read_bytes()
    receipt = source.OUTPUT.read_bytes()
    blob = hashlib.sha1(b"blob %d\0" % len(receipt) + receipt, usedforsecurity=False).hexdigest()
    if (
        sha256(reader) != lock["reader_sha256"]
        or sha256(design) != lock["plan_sha256"]
        or blob != lock["receipt_git_blob"]
    ):
        raise ValueError("Changed stage A registration, reader or receipt")
    release = source.parse(design)["release"]
    if (
        release["sha256"] != lock["source_sha256"]
        or release["revision"] != lock["release_revision"]
    ):
        raise ValueError("Changed stage A release")
    rows = read_release(release)
    replay = {
        "stage": "schema_only",
        "plan_sha256": sha256(design),
        "reader_sha256": sha256(reader),
        "source_sha256": release["sha256"],
        **source.inspect(rows),
    }
    if replay != source.parse(receipt) or len(rows) != lock["unique_cases"]:
        raise ValueError("Stage A inventory mismatch")
    return rows


def normalize(text):
    folded = unicodedata.normalize("NFKC", text).casefold().replace("’", "").replace("'", "")
    return " ".join(re.findall(r"[^\W_]+", folded))


@dataclass(frozen=True, slots=True, repr=False)
class References:
    exact: frozenset[str]
    normalized: frozenset[str]
    empty: int

    @classmethod
    def parse(cls, values):
        if isinstance(values, str) and not values.strip():
            return cls(frozenset(), frozenset(), 0)
        if not isinstance(values, list) or len(values) != 5 or not all(
            isinstance(value, str) and value.strip() for value in values
        ):
            raise ValueError("Expected five references or an explicit missing list")
        words = [normalize(value) for value in values]
        return cls(frozenset(values), frozenset(filter(None, words)), words.count(""))


def reference_counts(cells):
    present = [cell for cell in cells if cell.exact]
    return {
        "missing": len(cells) - len(present),
        "positions": 5 * len(present),
        "multiple_distinct": sum(len(cell.normalized) > 1 for cell in present),
        "five_distinct": sum(len(cell.normalized) == 5 for cell in present),
        "duplicates_within_role": sum(len(cell.normalized) + cell.empty < 5 for cell in present),
        "empty_after_normalization": sum(cell.empty for cell in present),
        "distinct_exact": len({v for cell in present for v in cell.exact}),
        "distinct_normalized": len({v for cell in present for v in cell.normalized}),
    }


def agreement(left, right):
    return sum(bool(a) and a == b for a, b in zip(left, right, strict=True))


def column_counts(rows, references):
    layout, columns, markers = {}, {}, {}
    scopes = {"root": rows, **{role: [r[f"{role}_audio_info"] for r in rows] for role in ROLES}}
    for scope, objects in scopes.items():
        signatures = {
            tuple(sorted(k for k in obj if source.field_name(k) == "*")) for obj in objects
        }
        count = 4 if scope == "root" else 1
        layout[scope] = len(signatures) == 1 and len(next(iter(signatures))) == count
        if not layout[scope]:
            continue
        for i, key in enumerate(next(iter(signatures)), 1):
            alias = f"root_{i}" if scope == "root" else f"{scope}_aux"
            columns[alias] = [obj[key] for obj in objects]
            tokens = set(re.findall("[a-z]+", re.sub("([a-z])([A-Z])", r"\1_\2", key).lower()))
            markers[alias] = [
                name for name, words in MARKERS.items() if tokens.intersection(words.split())
            ]

    fixed = {name: [r[name] for r in rows] for name in ("topic", "spoken_info", "speaker_gender")}
    all_columns = fixed | columns
    identities = {name: list(map(normalize, values)) for name, values in all_columns.items()}
    facts = {}
    for alias, values in columns.items():
        normalized = identities[alias]
        facts[alias] = {
            "markers": markers[alias],
            "distinct": len(set(values)),
            "normalized_distinct": len(set(normalized) - {""}),
            "taxonomy": Counter(TAXONOMY.get(v, "other") for v in values),
            "literal_neutral": values.count("neutral"),
            "short_emotion_code": sum(v in EMOTIONS for v in values),
            "matches": {
                other: {
                    "exact": agreement(values, column),
                    "normalized": agreement(normalized, identities[other]),
                }
                for other, column in all_columns.items()
                if other != alias
            },
            "matches_reference": {
                role: {
                    "exact": sum(v in c.exact for v, c in zip(values, cells, strict=True)),
                    "normalized": sum(
                        v in c.normalized for v, c in zip(normalized, cells, strict=True)
                    ),
                }
                for role, cells in references.items()
            },
        }
    return layout, facts


def pair_counts(first, second, matched):
    shared = first.normalized & second.normalized
    disjoint = len(first.normalized) == len(second.normalized) == 5 and not shared
    return {
        "cases": 1,
        "both_lists": int(bool(first.exact and second.exact)),
        "shared_exact_cases": int(bool(first.exact & second.exact)),
        "shared_normalized_cases": int(bool(shared)),
        "five_each_distinct_and_disjoint": int(disjoint),
        "directory_proxy_matches": int(matched),
        "disjoint_with_directory_proxy": int(disjoint and matched),
    }


def audit(rows):
    if not rows or len({r["case_id"] for r in rows}) != len(rows):
        raise ValueError("Expected unique nonempty source cases")
    references = {role: [] for role in ROLES}
    paths, genders = set(), set()
    owners = defaultdict(set)
    pairs, by_target = defaultdict(Counter), defaultdict(Counter)
    cues = Counter()
    all_match = 0
    for i, row in enumerate(rows):
        cue = TAXONOMY.get(row["spoken_info"], "other")
        cues[cue] += 1
        gender = row["speaker_gender"].casefold()
        genders.add(gender)
        matches = {}
        for role in ROLES:
            name = source.audio_reference(row, role)
            if name is None or name in paths:
                raise ValueError("Missing, unsafe or repeated input reference")
            paths.add(name)
            matches[role] = (
                gender in GENDERS and "/" in name and name.partition("/")[0].casefold() == gender
            )
            cell = References.parse(row[f"{role}_response"])
            references[role].append(cell)
            for value in cell.normalized:
                owners[value].add(i)
        all_match += all(matches.values())
        for left, right in combinations(ROLES, 2):
            counts = pair_counts(
                references[left][i], references[right][i], matches[left] and matches[right]
            )
            pairs[f"{left}+{right}"].update(counts)
            if (left, right) == ("target", "neutral") and cue in SUPPORTED:
                by_target[cue].update(counts)
    repeated = [indices for indices in owners.values() if len(indices) > 1]
    stable, columns = column_counts(rows, references)
    return {
        "cases": len(rows),
        "input_paths": len(paths),
        "author_reader_paths_after_neutral_skip": len(paths) - cues["age"] - cues["gender"],
        "spoken_info": cues,
        "supported_target_cases": sum(cues[code] for code in SUPPORTED),
        "by_target": dict(by_target),
        "actors": {
            "distinct_metadata_values": len(genders),
            "all_directories_match_known_gender": all_match,
        },
        "references": {role: reference_counts(cells) for role, cells in references.items()},
        "pairs": dict(pairs),
        "reuse": {
            "normalized_across_cases": len(repeated),
            "cases_affected": len({i for indices in repeated for i in indices}),
        },
        "stable_layout": stable,
        "columns": columns,
        "transcript_verified": False,
        "alternative_cue_verified": False,
        "actor_verified": False,
        "audio_verified": False,
        "public_example_overlap_checked": False,
        "ready_for_scoring": False,
    }


def summary():
    design = PLAN.read_bytes()
    plan = source.parse(design)
    rows = verified_rows(plan)
    facts = audit(rows)
    if facts["input_paths"] != plan["stage_a"]["distinct_input_paths"]:
        raise ValueError("Unexpected input path count")
    return {
        "stage": "mapping_audit",
        "plan_sha256": sha256(design),
        "reader_sha256": sha256(Path(__file__).read_bytes()),
        "stage_a_receipt_git_blob": plan["stage_a"]["receipt_git_blob"],
        "source_sha256": plan["stage_a"]["source_sha256"],
        "public_illustration_exposure_known": True,
        **facts,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    facts = summary()
    expected = (json.dumps(facts, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if args.verify:
        if OUTPUT.is_symlink() or not OUTPUT.is_file() or OUTPUT.read_bytes() != expected:
            raise ValueError("Changed EchoMind mapping audit")
    else:
        with OUTPUT.open("xb") as stream:
            stream.write(expected)
    print(json.dumps({"stage": facts["stage"], "cases": facts["cases"], "verify": args.verify}))


if __name__ == "__main__":
    main()
