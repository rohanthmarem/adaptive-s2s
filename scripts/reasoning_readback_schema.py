import argparse
import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

from scripts import reasoning_readback_lock as lock
from scripts.reasoning_readback_census import FIELDS, GRID, SILENCE, token_type, value_type

CENSUS = "9442e73e7e0ac79ff3f7401f11ef8de890184c2d55a5a2d356a2f44e29f0840a"
PINS = {
    "json": "1de3299baaa6a13d8bcd458a688c94f2288a0ecca8b5a6817a055b393f5a98a6",
    "alignment": "2205fa509c74c9d5d74ece299af7da530d76f651e38391d2b364a7417b0d6309",
}
KNOWN = FIELDS | set("""
phone phones phonemes phoneme phn phns unit units state states interval intervals
tier tiers segment segments token tokens label labels text value pronunciation
symbol symbols first last begin finish xmin xmax t1 t2 t0 t s e wb we w p
alignment alignments align ali timepoints bounds frames frame pos position
wordalignment wordalignments phonealignment phonealignments starttime endtime
startframe endframe stoptime begintime stoptimestamp starttimestamp endtimestamp
wordstart wordend wordduration dur length beginframe wordlabel phonelabel
orthography orth transcriptid utteranceid utterancecode sentenceid utterancename
wavfile filepath basename basename status annotator verified correction flag
mistake repeat noise condition alignmenttype actualtranscription notes comment
comments speakername recordingid recordingname channel room date style mode
""".split())
SENTINELS = {"", "-", "_", "--", "---", ".", "*", "?", "null", "none", "unknown", "na", "n/a",
             "nan", "not available", "n.a.", "nil", "not applicable", "correct", "same", "ok",
             "false", "true", "yes", "no", "wrong", "plain", "lombard"}
QUIET = SILENCE | {"", "#", "<eps>", "<s>", "</s>", "sil_b", "sil_e", "sil_s", "sil_i", "pause"}
CODE_NAME = re.compile(r"s([0-9]+)_([lp])_([a-z]{4}[0-9z][a-z])", re.I)


def field(name):
    normalized = re.sub("[ _-]", "", name.lower())
    if normalized.isdecimal():
        return "<index>"
    return normalized if normalized in KNOWN else "<unknown>"


def sentinel(value):
    value = value.strip().casefold()
    if value in SENTINELS:
        return "marker_" + value
    if GRID.fullmatch(value):
        return "command"
    if re.fullmatch("[^0-9a-z]+", value):
        return "punctuation"
    return value_type(value)


def size(value):
    if value < 0:
        return "negative"
    if value == 0:
        return "zero"
    return "10e" + str(max(-8, min(9, math.floor(math.log10(value)))))


def describe(value):
    if isinstance(value, str):
        word = value.strip().casefold()
        if word in QUIET:
            return "quiet_" + word
        if word in {"<unk>", "unk", "oov", "!unk"}:
            return "unknown_speech"
        if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", word) and len(word) > 1:
            return "numeric_string_" + size(float(word))
        return token_type(word)
    if type(value) in (float, int) and math.isfinite(value):
        return type(value).__name__ + "_" + size(value)
    return type(value).__name__


def assess_column(report, column, values, expected):
    if not values or not all(isinstance(x, str) for x in values):
        return
    words = [x.strip().casefold() for x in values if x.strip().casefold() not in QUIET]
    if len(words) != 6:
        report[column]["other_than_six"] += 1
        return
    categories = [token_type(w) for w in words]
    correct = ("grid_word", "grid_word", "grid_word", "letter", "digit_word", "grid_word")
    if categories[4] == "digit":
        categories[4] = "digit_word"
    if (tuple(categories) != correct or words[0] not in {'bin', 'lay', 'place', 'set'}
            or words[1] not in {'blue', 'green', 'red', 'white'}
            or words[2] not in {'at', 'by', 'in', 'with'}
            or words[3] == 'w' or words[5] not in {'again', 'now', 'please', 'soon'}):
        report[column]["six_unrecognized"] += 1
        return
    numbers = "zero one two three four five six seven eight nine".split()
    digit = words[4] if words[4].isdecimal() else str(numbers.index(words[4]))
    reconstructed = "".join(w[0] for w in words[:4]) + digit.replace("0", "z") + words[5][0]
    report[column]["six_match" if reconstructed == expected else "six_differ"] += 1


def walk(node, expected, profile, text, route="$", depth=0):
    lock.require(depth < 12 and len(profile) <= 256, "schema_complexity")
    counts = profile[route]
    if isinstance(node, dict):
        counts["mapping"] += 1
        for key, child in node.items():
            walk(child, expected, profile, text, route + "/" + field(key), depth + 1)
    elif isinstance(node, list):
        counts["arrays"] += 1
        counts["length_" + str(min(50, len(node)))] += 1
        child_route = route + "/[]"
        if node and all(type(v) is dict for v in node):
            for key in node[0]:
                assess_column(text, child_route + "/" + field(key), [v.get(key) for v in node], expected)
        elif node and all(type(v) is list and len(v) == len(node[0]) <= 6 for v in node):
            for i in range(len(node[0])):
                assess_column(text, child_route + f"/{i}", [v[i] for v in node], expected)
                for row in node:
                    walk(row[i], expected, profile, text, child_route + f"/{i}", depth + 1)
            return
        else:
            assess_column(text, child_route, node, expected)
        for child in node:
            walk(child, expected, profile, text, child_route, depth + 1)
    else:
        counts[describe(node)] += 1


def commonality(values):
    counts = Counter(values)
    return {"distinct": len(counts), "largest_bin": max(counts.values(), default=0),
            "marker_kinds": Counter(map(sentinel, values)),
            "string_lengths": Counter(str(min(64, len(x))) for x in values)}


def metadata(zipped, members):
    columns = defaultdict(list)
    totals = Counter()
    keys = Counter()
    trans = Counter()
    speakers = set()
    codes = defaultdict(set)
    counts = Counter()
    file_sizes = Counter()
    for path, item in members.items():
        match = re.fullmatch("s([0-9]+)", path.stem, re.I)
        lock.require(match and path.suffix.lower() == ".json", "metadata_filename")
        speaker = int(match[1])
        speakers.add(speaker)
        records = lock.decode(zipped.read(item))
        file_sizes[str(len(records))] += 1
        for raw in records:
            row = {k.strip().casefold(): v.strip().lower() for k, v in raw.items()}
            lock.require(len(row) == len(raw), "ambiguous_metadata")
            for k, value in row.items():
                if k in ("block", "index", "subindex"):
                    columns[k].append(value)
                elif k not in ("spkr", "cond", "utterance"):
                    columns[field(k)].append(value)
            totals["rows"] += 1
            if row["spkr"] != path.stem.lower():
                totals["speaker_disagreement"] += 1
            code = row["utterance"]
            spoken = row["transcription"]
            if not GRID.fullmatch(code):
                totals["malformed_target"] += 1
                continue
            key = speaker, row["cond"], code
            keys[key] += 1
            codes[speaker].add(code)
            kind = sentinel(spoken)
            if kind == "command":
                totals["explicit_same" if spoken == code else "explicit_different"] += 1
                trans[(speaker, row["cond"], spoken)] += 1
            counts[kind] += 1
    shared = Counter()
    for speaker in speakers:
        for other in speakers:
            if other > speaker:
                shared[str(len(codes[speaker] & codes[other]))] += 1
    report = {"fields": {k: commonality(v) for k, v in columns.items()},
              "speakers": len(speakers), "matches_nominal_speakers": speakers == set(range(2, 56)),
              "rows_per_speaker": file_sizes, "events": totals, "actual_kinds": counts,
              "targets_per_speaker": Counter(str(len(s)) for s in codes.values()),
              "pairwise_list_intersection": shared,
              "known_list_intersections": [len(codes[x] & codes[y]) for x, y in ((6, 29), (25, 26))],
              "duplicate_keys": sum(keys.values()) - len(keys)}
    return report, set(keys), set(trans)


def evaluate(plan, stamps):
    with lock.archive(plan, "json", stamps["json"]) as (_, archive, table):
        info, keys, explicit = metadata(archive, table)
    profile = defaultdict(Counter)
    text = defaultdict(Counter)
    aligned = set()
    with lock.archive(plan, "alignment", stamps["alignment"]) as (_, archive, table):
        for path, item in table.items():
            match = CODE_NAME.fullmatch(path.stem)
            lock.require(match and path.suffix.lower() == ".json", "alignment_filename")
            key = (int(match[1]), match[2].lower(), match[3].lower())
            aligned.add(key)
            walk(lock.decode(archive.read(item)), key[2], profile, text)
        duplicates = len(table) - len(aligned)
    join = {"matched": len(keys & aligned), "metadata_only": len(keys - aligned),
            "alignment_only": len(aligned - keys), "alignment_duplicates": duplicates,
            "transcript_keys_in_alignment": len(aligned & explicit),
            "transcript_keys_only_in_alignment": len((aligned - keys) & explicit)}
    return {"pass": bool(profile), "metadata": info, "alignment_fields": dict(profile),
            "lexical_coverage": dict(text), "join": join, "archives": stamps,
            "audio_accessed": False, "independent_listening": False}


def binding():
    plan, expected, _ = lock.chain("census")
    census = lock.decode(lock.committed(lock.receipt("census"), CENSUS))
    lock.require(all(census[k] == v for k, v in expected.items()) and census["pass"] is True
                 and census["metrics"]["pass"] is True, "census_stop")
    stamps = census["metrics"]["archives"]
    lock.require({k: v["sha256"] for k, v in stamps.items()} == PINS, "metadata_pins")
    return plan, {"study": "P100", "stage": "schema", "plan": lock.PLAN_SHA, "previous": CENSUS,
                  "sources": lock.sources("schema")}, stamps


def run(until=None):
    lock.single_thread()
    target = lock.receipt("schema")
    attempt = lock.ROOT / "schema.started.json"
    lock.require(not target.exists() and not attempt.exists(), "stage_already_attempted")
    plan, identity, stamps = binding()
    started = time.monotonic()
    result = {**identity, "pass": False, "start": lock.now()}
    result["attempt"] = lock.seal(attempt, result)
    try:
        with lock.limits("census", until):
            lock.require(Path(__file__).resolve() == Path.cwd() / "scripts/reasoning_readback_schema.py",
                         "stage_source")
            summary = evaluate(plan, stamps)
            lock.require(binding() == (plan, identity, stamps), "changed_pins")
        result.update(metrics=summary, **{"pass": summary["pass"] is True})
    except Exception as exc:
        result["stop"] = str(exc) if isinstance(exc, lock.Stop) else type(exc).__name__
    result.update(end=lock.now(), elapsed_s=time.monotonic() - started, peak_rss_bytes=lock.peak())
    lock.seal(target, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--until", type=int)
    outcome = run(parser.parse_args().until)
    print(json.dumps(outcome, sort_keys=True, allow_nan=False))
    raise SystemExit(0 if outcome["pass"] else 1)
