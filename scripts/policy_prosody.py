from __future__ import annotations

import argparse
import csv
import hashlib
import http.client
import io
import json
import os
import re
import ssl
import subprocess
import sys
import tempfile
import unicodedata
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "experiments/policy/prosody"
PLAN = STUDY / "plan.json"
RESULT = STUDY / "census.json"
REGISTERED_PLAN = "7cc5afc9660c1203019d63ad234b8cdbec6b5d2a"
SOURCE = "GiulioZh/ProsodyEmoji"
REVISION = "4d077cb5e395b3d8b9041b2f1fba92c414c0708a"
CACHE = ROOT / "out/policy/prosody" / REVISION
AUDIO_META = "metadata.csv"
READERS = "speakers_metadata.csv"
LISTENERS = "listeners_metadata.csv"
RQ1 = "analysis/data/RQ1_data.csv"
RQ2 = "analysis/data/RQ2_data.csv"
FILES = (
    "README.md",
    AUDIO_META,
    READERS,
    LISTENERS,
    RQ1,
    RQ2,
    "analysis/scripts/rq1.R",
    "analysis/scripts/rq2.R",
)
MAX_BYTES = 2 * 1024**2


class AuditFailure(Exception):
    pass


def require(condition, reason):
    if not condition:
        raise AuditFailure(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def registration():
    data = PLAN.read_bytes()
    blob = subprocess.check_output(
        ["git", "hash-object", "--stdin"], cwd=ROOT, input=data, stderr=subprocess.DEVNULL, timeout=4,
    )
    require(blob.decode().strip() == REGISTERED_PLAN, "registration_changed")
    plan = json.loads(data)
    release = plan["release"]
    require(release["repository"] == SOURCE, "repository_mismatch")
    require(release["revision"] == REVISION, "revision_mismatch")
    require(tuple(release["public_files"]) == FILES, "files_mismatch")
    require(plan["votes"]["min_listeners"] == 3, "threshold_mismatch")
    require(plan["votes"]["threshold_numerator"] == 2, "threshold_mismatch")
    require(plan["votes"]["threshold_denominator"] == 3, "threshold_mismatch")
    return digest(data)


def check_cache():
    paths = [CACHE / name for name in FILES]
    require(all(path.resolve() == path for path in paths), "nonlocal_cache")
    tracked = subprocess.run(
        ["git", "ls-files", "--", str(CACHE)],
        cwd=ROOT,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=4,
        check=True,
    )
    require(not tracked.stdout, "tracked_metadata")
    ignored = subprocess.run(
        ["git", "check-ignore", "--", *(str(path.relative_to(ROOT)) for path in paths)],
        cwd=ROOT,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=4,
    )
    require(len(ignored.stdout.splitlines()) == len(paths), "unignored_metadata")


def check_file(name, data):
    require(name in FILES, "file_outside_protocol")
    require(0 < len(data) <= MAX_BYTES and b"\x00" not in data, "invalid_size_or_encoding")
    content = data.decode("utf-8-sig")
    require(not content.lstrip().startswith(("<", "version https://git-lfs")), "unexpected_body")
    if name == "README.md":
        require("license: cc-by-4.0" in content, "license_mismatch")
    elif name.endswith(".R"):
        expected = Path(name).stem.upper() + "_data.csv"
        require(expected in content, "analysis_mismatch")
    else:
        require("," in content.splitlines()[0], "invalid_csv")
    return content


def download(name):
    require(name in FILES, "file_outside_protocol")
    context = ssl.create_default_context()
    if Path("/etc/ssl/cert.pem").is_file():
        context.load_verify_locations("/etc/ssl/cert.pem")
    for route in ("raw", "resolve"):
        url = f"https://huggingface.co/datasets/{SOURCE}/{route}/{REVISION}/{name}"
        try:
            with urllib.request.urlopen(url, timeout=4, context=context) as response:
                final = urllib.parse.urlsplit(response.url)
                require(final.scheme == "https", "insecure_redirect")
                require(
                    final.hostname == "huggingface.co" or final.hostname.endswith(".huggingface.co"),
                    "unexpected_host",
                )
                require(response.headers.get("x-repo-commit", REVISION) == REVISION, "unexpected_commit")
                data = response.read(MAX_BYTES + 1)
            check_file(name, data)
            return data
        except (OSError, http.client.HTTPException, UnicodeError, AuditFailure):
            continue
    raise AuditFailure("metadata_fetch_failed")


def fetch():
    registration()
    check_cache()
    sealed = json.loads(RESULT.read_bytes())["sources"] if RESULT.exists() else {}
    for name in FILES:
        path = CACHE / name
        if path.exists():
            data = path.read_bytes()
            check_file(name, data)
            if name in sealed:
                require(digest(data) == sealed[name]["sha256"], "sealed_source_changed")
            else:
                require(download(name) == data, "unverified_local_source")
        else:
            data = download(name)
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            with tempfile.NamedTemporaryFile(dir=path.parent) as stream:
                stream.write(data)
                stream.flush()
                os.link(stream.name, path)
        print("pinned", name, path.stat().st_size, flush=True)


def clean_header(value):
    return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")


def parse_csv(content):
    reader = csv.reader(io.StringIO(content, newline=""), strict=True)
    headers = [clean_header(item) for item in next(reader)]
    require(len(set(headers)) == len(headers) and 1 < len(headers) < 128, "invalid_schema")
    known = {
        "file_name", "transcription", "utterance_id", "participant_id", "age", "gender",
        "listener_id", "speaker_id", "speaker", "listener", "two_emojis", "similar_sounding",
    }
    require(not known.isdisjoint(headers), "unrecognized_schema")
    require(all(len(value) <= 64 for value in headers), "unexpected_header")
    rows = []
    malformed = 0
    for row in reader:
        if len(row) != len(headers):
            malformed += 1
            continue
        rows.append(dict(zip(headers, (item.strip() for item in row))))
    return rows, {
        "rows": len(rows) + malformed,
        "malformed_rows": malformed,
        "duplicate_rows": len(rows) - len({tuple(row.values()) for row in rows}),
        "columns": [
            name if re.fullmatch(r"[a-z][a-z0-9_]*", name) and not re.search(r"[0-9]{3,}", name)
            else "masked" for name in headers
        ],
    }


def read_inputs():
    check_cache()
    tables, inventory = {}, {}
    for name in FILES:
        data = (CACHE / name).read_bytes()
        content = check_file(name, data)
        inventory[name] = {"bytes": len(data), "sha256": digest(data)}
        if name.endswith(".csv"):
            tables[name], summary = parse_csv(content)
            inventory[name].update(summary)
    return tables, inventory


READER = ("speaker_id", "reader_id", "speaker", "reader", "speakerid")
LISTENER = ("listener_id", "listener", "rater_id", "listenerid")
SCRIPT = ("utterance_id", "base_utterance_id", "sentence_id", "script_id", "text_id")
PARTICIPANT = ("participant_id", "participant", "id")
PAIR = ("pair_id", "recording_pair_id", "audio_pair_id")
FILENAME = ("file_name", "filename", "audio_path", "wav_path", "recording_file")
TWO = ("two_emojis",)
MISSING = {"", "na", "nan", "none", "null", "<na>", "n/a"}
REFERENCE_PAIRS = [
    (f"{stem}{a}", f"{stem}{b}")
    for stem in ("file", "filename", "file_name", "recording", "audio", "wav")
    for a, b in (("1", "2"), ("_1", "_2"), ("_a", "_b"))
]


def field(row, names):
    for key in names:
        value = row.get(key, "")
        if value.casefold() not in MISSING:
            return value
    return ""


def flag(value):
    value = value.casefold()
    if value in {"yes", "true", "1", "1.0"}:
        return "yes"
    if value in {"no", "false", "0", "0.0"}:
        return "no"
    return "missing" if value in MISSING else "unknown"


def emoji(row):
    if "emoji" not in row:
        return None
    cue = unicodedata.normalize("NFKC", row["emoji"]).replace("\ufe0f", "").strip()
    if cue.casefold() in MISSING | {"no_emoji", "no emoji", "noemoji", "without_emoji"}:
        return ""
    if any(0x1F000 <= ord(c) <= 0x1FAFF or 0x2600 <= ord(c) <= 0x27BF for c in cue):
        return cue
    return None


def words(row):
    text = unicodedata.normalize("NFKC", field(row, ("transcription", "transcript"))).replace("\ufe0f", "")
    cue = emoji(row)
    if cue:
        text = text.replace(cue, " ")
    return " ".join(text.casefold().split())


def contrast(a, b):
    left, right = emoji(a), emoji(b)
    if left is None or right is None:
        return "unknown"
    if left == right:
        return "same"
    return "yes" if left and right else "no"


def resolution_options(rows, two):
    if len(rows) < 2:
        return "insufficient_takes", None
    if len(rows) > 2 and any(emoji(row) is None for row in rows):
        return "unknown_alternative", None
    match = None
    for a, b in combinations(rows, 2):
        kind = contrast(a, b)
        if kind == "unknown" and len(rows) == 2:
            return "unknown_alternative", None
        if kind != two:
            continue
        if match is not None:
            return "multiple_candidate_pairs", None
        match = (a, b)
    return ("matched", match) if match else ("alternative_mismatch", None)


def distinct(rows, names):
    return {field(row, names) for row in rows} - {""}


def counts(values):
    return dict(sorted(Counter(values).items()))


def overlap(left, right):
    return {
        "left": len(left),
        "right": len(right),
        "intersection": len(left & right),
        "left_only": len(left - right),
        "right_only": len(right - left),
    }


def coverage(rows, names):
    present = [value for row in rows if (value := field(row, names))]
    return {
        "present": len(present),
        "distinct": len(set(present)),
        "missing": len(rows) - len(present),
    }


def metadata_stats(tables):
    metadata = tables[AUDIO_META]
    speakers = distinct(tables[READERS], READER + PARTICIPANT)
    listeners = distinct(tables[LISTENERS], LISTENER + PARTICIPANT)
    scripts = defaultdict(list)
    filenames = distinct(metadata, FILENAME)
    for row in metadata:
        if text := words(row):
            scripts[text].append(row)
    components = [
        set(re.findall(r"[A-Za-z0-9]+", str(Path(name).with_suffix("")))) for name in filenames
    ]
    return {
        "recording_references": coverage(metadata, FILENAME),
        "reader_inventory": coverage(tables[READERS], READER + PARTICIPANT),
        "listener_inventory": coverage(tables[LISTENERS], LISTENER + PARTICIPANT),
        "recording_reader_ids": coverage(metadata, READER + ("participant_id",)),
        "recording_utterance_ids": coverage(metadata, SCRIPT),
        "reader_id_inventory_vs_recordings": overlap(speakers, distinct(metadata, READER + ("participant_id",))),
        "reader_id_inventory_vs_rq1": overlap(speakers, distinct(tables[RQ1], READER)),
        "reader_id_inventory_vs_rq2": overlap(speakers, distinct(tables[RQ2], READER)),
        "writer_intent_presence": sum(bool(field(r, ("ex1_intent",))) for r in metadata),
        "ex2_presence_unverified_role": sum(bool(field(r, ("ex2_interpretation",))) for r in metadata),
        "cue_status": counts(
            "unknown" if emoji(row) is None else "marked" if emoji(row) else "blank_or_unmarked"
            for row in metadata
        ),
        "missing_words": sum(not words(r) for r in metadata),
        "canonical_wordings": len(scripts),
        "wordings_with_multiple_recordings": sum(len(rows) > 1 for rows in scripts.values()),
        "wordings_with_distinct_marked_cues": sum(
            len({emoji(r) for r in rows if emoji(r)}) > 1 for rows in scripts.values()
        ),
        "wordings_with_marked_and_blank": sum(
            any(emoji(r) for r in rows) and any(emoji(r) == "" for r in rows)
            for rows in scripts.values()
        ),
        "filename_component_hits_diagnostic_only": {
            "reader_inventory": component_hits(components, speakers),
            "rq2_utterance_ids": component_hits(components, distinct(tables[RQ2], SCRIPT)),
        },
        "listener_inventory_vs_rq1": overlap(listeners, distinct(tables[RQ1], LISTENER)),
        "listener_inventory_vs_rq2": overlap(listeners, distinct(tables[RQ2], LISTENER)),
    }


def component_hits(components, ids):
    return counts(("none", "one", "multiple")[min(2, len(parts & ids))] for parts in components)


def listener_vote(row):
    distinct_sounding = row.get("similar_sounding", "").casefold()
    correct = flag(row.get("is_correct", ""))
    passed = flag(row.get("is_pass", ""))
    if any(flag(row.get(key, "")) == "yes" for key in ("is_skip", "is_tie", "skip", "tie")):
        return "explicit_skip_or_tie"
    if passed == "yes":
        return "conflicting_pass_and_correct" if correct == "yes" else "pass_subtype_unresolved"
    if passed != "no" or correct not in {"yes", "no"} or distinct_sounding not in {"yes", "no"}:
        return "unresolved_vote"
    if distinct_sounding == "yes":
        return "similar_correct" if correct == "yes" else "similar_incorrect"
    return "different_correct" if correct == "yes" else "different_incorrect"


def block_summary(rows):
    blocks = Counter()
    missing = 0
    complete = 0
    for row in rows:
        script, reader, two = field(row, SCRIPT), field(row, READER), flag(field(row, TWO))
        if script and two in {"yes", "no"}:
            blocks[reader, script, two] += 1
            complete += bool(reader)
        else:
            missing += 1
    return {
        "blocks": len(blocks),
        "rows_with_script_reader_contrast": complete,
        "rows_with_script_contrast_only": sum(blocks.values()) - complete,
        "rows_missing_script_or_contrast": missing,
        "blocks_under_three_rows": sum(n < 3 for n in blocks.values()),
        "blocks_above_three_rows": sum(n > 3 for n in blocks.values()),
    }


def vote_stats(rows, rq2):
    fields = ("two_emojis", "similar_sounding", "is_correct", "is_pass") if rq2 else ("two_emojis", "target")
    optional = [key for key in ("is_skip", "is_tie", "skip", "tie") if any(key in row for row in rows)]
    report = {
        "listeners": coverage(rows, LISTENER),
        "readers": coverage(rows, READER),
        "utterances": coverage(rows, SCRIPT),
        "pair_ids": coverage(rows, PAIR),
        "complete_recording_ref_rows": sum(
            any(row.get(a) and row.get(b) for a, b in REFERENCE_PAIRS) for row in rows
        ),
        "diagnostic_blocks_not_pairs": block_summary(rows),
        "flag_counts": {key: counts(flag(row.get(key, "")) for row in rows) for key in (*fields, *optional)},
    }
    if rq2:
        report["vote_partition"] = counts(listener_vote(row) for row in rows)
        report["row_only_upper_bound_pairs"] = min(
            len(rows) // 3, report["vote_partition"].get("different_correct", 0) // 2
        )
        report["vote_by_contrast"] = counts(
            f"{flag(field(row, TWO))}_{listener_vote(row)}" for row in rows
        )
    return report


class RecordingIndex:
    def __init__(self, rows):
        self.paths = defaultdict(list)
        self.basenames = defaultdict(list)
        self.pairs = defaultdict(list)
        self.readings = defaultdict(list)
        for row in rows:
            name = field(row, FILENAME)
            if name:
                self.paths[name].append(row)
                self.basenames[Path(name).name].append(row)
            if pair := field(row, PAIR):
                self.pairs[pair].append(row)
            reader = field(row, READER + ("participant_id",))
            script = field(row, SCRIPT)
            if reader and script:
                self.readings[reader, script].append(row)

    def referenced(self, name):
        rows = self.paths.get(name, self.basenames.get(name, []))
        return rows[0] if len(rows) == 1 else None

    def resolve(self, row):
        reader = field(row, READER)
        script = field(row, SCRIPT)
        pair_id = field(row, PAIR)
        two = flag(field(row, TWO))
        if two not in {"yes", "no"}:
            return "unknown_contrast", None
        refs = [(row.get(a), row.get(b)) for a, b in REFERENCE_PAIRS if a in row or b in row]
        if refs:
            if len(refs) != 1 or not all(refs[0]):
                return "incomplete_recording_refs", None
            rows = [self.referenced(name) for name in refs[0]]
            if any(r is None for r in rows):
                return "unresolved_recording_refs", None
        elif pair_id and self.pairs:
            rows = self.pairs.get(pair_id, [])
            if len(rows) != 2:
                return "unresolved_pair_id", None
        elif not reader or not script:
            return "missing_reader_or_utterance_key", None
        elif not self.readings:
            return "no_recording_reader_utterance_keys", None
        else:
            rows = self.readings.get((reader, script), [])
        reason, pair = resolution_options(rows, two)
        if not pair:
            return reason, None
        a, b = pair
        files = [field(r, FILENAME) for r in pair]
        if not all(files) or files[0] == files[1] or any(len(self.paths[f]) != 1 for f in files):
            return "invalid_recording_identity", None
        readers = [field(r, READER + ("participant_id",)) for r in pair]
        if not reader and not all(readers):
            return "missing_recording_reader", None
        identities = {reader, *readers} - {""}
        if len(identities) != 1:
            return "reader_conflict", None
        if len({script, field(a, SCRIPT), field(b, SCRIPT)} - {""}) > 1:
            return "utterance_conflict", None
        if len({pair_id, field(a, PAIR), field(b, PAIR)} - {""}) > 1:
            return "pair_id_conflict", None
        if not words(a) or words(a) != words(b):
            return "missing_or_mismatched_words", None
        key = (tuple(sorted(files)), identities.pop(), words(a), two)
        return "linked", key


def collect_links(index, rows):
    partition = Counter()
    votes = defaultdict(lambda: defaultdict(list))
    incomplete = set()
    for row in rows:
        reason, pair = index.resolve(row)
        listener = field(row, LISTENER)
        if not listener:
            reason = "missing_listener"
            if pair:
                incomplete.add(pair)
        elif pair:
            votes[pair][listener].append(row)
        partition[reason] += 1
    return dict(partition), votes, incomplete


def block_keys(rows):
    return {
        (field(r, READER), field(r, SCRIPT), field(r, LISTENER), flag(field(r, TWO)))
        for r in rows
        if field(r, SCRIPT) and field(r, LISTENER)
    }


def deduplicate(voters):
    return {
        listener: {tuple(sorted(row.items())) for row in records}
        for listener, records in voters.items()
    }


def assignment_stats(pairs):
    all_votes = [rows for voters in pairs.values() for rows in voters.values()]
    return {
        "recording_pairs": len(pairs),
        "distinct_listener_assignments": len(all_votes),
        "pairs_below_three_listeners": sum(len(voters) < 3 for voters in pairs.values()),
        "pairs_above_three_listeners": sum(len(voters) > 3 for voters in pairs.values()),
        "repeated_assignments": sum(len(rows) > 1 for rows in all_votes),
        "duplicate_rows": sum(len(rows) - len({tuple(r.items()) for r in rows}) for rows in all_votes),
        "conflicting_assignments": sum(
            len({tuple(r.items()) for r in rows}) > 1 for rows in all_votes
        ),
    }


def summarize_pairs(first, second, malformed, incomplete):
    partition = Counter()
    conflicts = defaultdict(set)
    outcomes = []
    for pair in first.keys() | second.keys():
        for recording in pair[0]:
            conflicts[recording].add(pair[1])
    for pair in first.keys() | second.keys():
        left = deduplicate(first.get(pair, {}))
        right = deduplicate(second.get(pair, {}))
        if pair in incomplete:
            reason = "incomplete_listener_denominator"
        elif not left:
            reason = "rq2_only"
        elif not right:
            reason = "rq1_only"
        elif any(len(conflicts[name]) != 1 for name in pair[0]):
            reason = "inconsistent_reader_assignments"
        elif left.keys() != right.keys():
            reason = "listener_membership_mismatch"
        elif any(len(votes) != 1 for votes in (*left.values(), *right.values())):
            reason = "conflicting_duplicate_votes"
        elif malformed:
            reason = "malformed_source_rows"
        else:
            choices = [listener_vote(rows[0]) for rows in second[pair].values()]
            if "conflicting_pass_and_correct" in choices:
                reason = "contradictory_vote_flags"
            elif len(choices) < 3:
                reason = "insufficient_listeners"
            elif 3 * choices.count("different_correct") < 2 * len(choices):
                reason = "insufficient_joint_agreement"
            else:
                reason = "meets_metadata_threshold"
                outcomes.append(pair)
        partition[reason] += 1
    return {
        "rq1": assignment_stats(first),
        "rq2": assignment_stats(second),
        "pair_union": len(first.keys() | second.keys()),
        "pair_partition": dict(partition),
        "strong_pairs": len(outcomes),
        "strong_readers": len({pair[1] for pair in outcomes}),
        "strong_wordings": len({pair[2] for pair in outcomes}),
        "strong_contrast": counts(pair[3] for pair in outcomes),
    }


def census(tables, inventory):
    index = RecordingIndex(tables[AUDIO_META])
    first_partition, first, missing_first = collect_links(index, tables[RQ1])
    second_partition, second, missing_second = collect_links(index, tables[RQ2])
    malformed = sum(entry.get("malformed_rows", 0) for entry in inventory.values())
    pairs = summarize_pairs(first, second, malformed, missing_first | missing_second)
    reasons = []
    for path, partition, linked in ((RQ1, first_partition, first), (RQ2, second_partition, second)):
        require(sum(partition.values()) == len(tables[path]), "unaccounted_source_rows")
        require(
            sum(len(records) for voters in linked.values() for records in voters.values())
            == partition.get("linked", 0),
            "unaccounted_assignments",
        )
        if partition.get("linked", 0) != len(tables[path]) or not partition:
            reasons.append("incomplete_" + Path(path).stem.lower())
    if malformed:
        reasons.append("malformed_rows")
    require(sum(pairs["pair_partition"].values()) == pairs["pair_union"], "unaccounted_pairs")
    resolved_outcomes = {"insufficient_listeners", "insufficient_joint_agreement", "meets_metadata_threshold"}
    if pairs["pair_partition"].keys() - resolved_outcomes:
        reasons.append("incomplete_pair_evidence")
    if any(listener_vote(row) == "unresolved_vote" for row in tables[RQ2]):
        reasons.append("unresolved_vote_flags")
    if not pairs["pair_union"]:
        status = "no_verified_links"
    elif pairs["strong_pairs"]:
        status = "supported_subset"
    else:
        status = "no_confirmed_strong_subset"
    return {
        "recordings": metadata_stats(tables),
        "rq1": vote_stats(tables[RQ1], False),
        "rq2": vote_stats(tables[RQ2], True),
        "diagnostics": {
            "reader_id_overlap": overlap(distinct(tables[RQ1], READER), distinct(tables[RQ2], READER)),
            "utterance_id_overlap": overlap(distinct(tables[RQ1], SCRIPT), distinct(tables[RQ2], SCRIPT)),
            "listener_id_overlap": overlap(distinct(tables[RQ1], LISTENER), distinct(tables[RQ2], LISTENER)),
            "assignment_key_overlap_nonidentifying": overlap(block_keys(tables[RQ1]), block_keys(tables[RQ2])),
        },
        "linkage": {"rq1_row_partition": first_partition, "rq2_row_partition": second_partition, **pairs},
        "status": status,
        "incomplete": reasons,
        "total_strong_pairs_in_release": None if reasons else pairs["strong_pairs"],
        "spoken_word_equivalence": "unverified",
        "training_overlap": "unverified",
    }


def population_check(tables, inventory):
    release = json.loads(PLAN.read_bytes())["release"]
    paper, card = release["paper_counts"], release["card_counts"]
    listeners = distinct(tables[RQ2], LISTENER)
    return {
        "metadata_rows_minus_paper_recordings": inventory[AUDIO_META]["rows"] - paper["recordings"],
        "reader_rows_minus_card": inventory[READERS]["rows"] - card["readers"],
        "reader_rows_minus_paper": inventory[READERS]["rows"] - paper["readers"],
        "listener_rows_minus_card": inventory[LISTENERS]["rows"] - card["combined_listeners"],
        "rq2_listeners_minus_paper_experiment_3": (
            len(listeners) - paper["experiment_3_listeners"] if listeners else None
        ),
    }


def make_report():
    protocol = registration()
    tables, inventory = read_inputs()
    return {
        "study": "P13",
        "repository": SOURCE,
        "revision": REVISION,
        "registered_blob": REGISTERED_PLAN,
        "protocol_sha256": protocol,
        "program_sha256": digest(Path(__file__).read_bytes()),
        "tests_sha256": digest((ROOT / "tests/test_policy_prosody.py").read_bytes()),
        "sources": inventory,
        "population_check": population_check(tables, inventory),
        **census(tables, inventory),
    }


def encoded(report):
    return (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["fetch", "audit", "verify"])
    action = parser.parse_args().action
    if action == "fetch":
        fetch()
        return
    report = make_report()
    expected = encoded(report)
    if action == "audit" and not RESULT.exists():
        with RESULT.open("xb") as stream:
            stream.write(expected)
    require(RESULT.read_bytes() == expected, "census_mismatch")
    if action == "audit":
        print(expected.decode("utf-8"))
    print(action, report["status"], digest(expected))


if __name__ == "__main__":
    try:
        main()
    except AuditFailure as error:
        sys.exit(str(error))
    except Exception as error:
        sys.exit(type(error).__name__)
