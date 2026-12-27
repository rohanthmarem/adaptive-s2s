import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path, PurePosixPath
from urllib.request import Request, urlopen

from policy_iud import AUTHOR_SPLIT, METADATA, PROJECT, REVISION, SOURCE, SPLIT, TREE, read, save, sha, stamp

WAVE = re.compile(r"data/(pid_[fm]0\d{1,2})/(pid_[fm]\d\d)_(\d{3})_i([12])\.wav")
LINKS = frozenset(
    "at above to from by near next below up down left right towards toward on over off under beside along across "
    "into in inside outside of behind out with around between through front onto past and or after before without "
    "away close for then against alongside underneath".split()
)


def words(text):
    return tuple(re.findall(r"[a-z0-9]+", text.lower()))


def template(text):
    shape = []
    for word in words(text)[1:]:
        if word in ("a", "an", "the", "this", "that"):
            continue
        slot = word if word in LINKS else "_"
        if slot != "_" or not shape or shape[-1] != slot:
            shape.append(slot)
    return " ".join(shape)


def rank(key):
    return hashlib.sha256(("iud-v1/12-27/" + key).encode()).hexdigest()


def partition(inputs, speakers):
    groups = defaultdict(list)
    for code, text in inputs.items():
        groups[template(text)].append(code)
    mandatory = {shape for shape, ids in groups.items() if set(ids).intersection(AUTHOR_SPLIT)}
    extra = sorted(set(groups) - mandatory, key=rank)
    reserved = mandatory | set(extra[:10 - len(mandatory)])
    held = {code for shape in reserved for code in groups[shape]}
    held_speakers = {
        person for prefix in ("pid_f", "pid_m")
        for person in sorted([s for s in speakers if s.startswith(prefix)], key=rank)[:4]
    }
    if len(held_speakers) != 8 or len(held) != 15 or len(reserved) != 10 or len(groups) != 28:
        raise ValueError("Unexpected family or speaker partition")
    return held, held_speakers


def section(person_held, instruction_held):
    if person_held and instruction_held:
        return "blind"
    if person_held:
        return "new_speaker"
    return "new_instruction" if instruction_held else "fit"


def get(url, limit):
    request = Request(url, headers={"User-Agent": "iud-corpus-audit"})
    with urlopen(request, timeout=10) as response:
        raw = response.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("Release object exceeds the download limit")
    return raw


def verify_blob(row, raw):
    identifier = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    if len(raw) != row["size"] or identifier != row["sha"]:
        raise ValueError("Public corpus identity mismatch")


def acquire(row, path, limit, online):
    if not 0 < row["size"] <= limit or path.is_symlink():
        raise ValueError("Expected a bounded local file")
    if path.exists():
        if path.stat().st_size != row["size"]:
            raise ValueError("Unexpected cached length")
        raw = path.read_bytes()
    elif online:
        raw = get(f"https://raw.githubusercontent.com/{PROJECT}/{REVISION}/" + row["path"], row["size"])
        verify_blob(row, raw)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".download")
        temporary.write_bytes(raw)
        temporary.replace(path)
    else:
        raise FileNotFoundError("Missing published object")
    verify_blob(row, raw)
    return raw


def published(online=False):
    if online and not TREE.exists():
        SOURCE.mkdir(parents=True, exist_ok=True)
        raw = get(f"https://api.github.com/repos/{PROJECT}/git/trees/{REVISION}?recursive=1", 2_000_000)
        if json.loads(raw)["sha"] != REVISION:
            raise ValueError("Unexpected revision")
        TREE.write_bytes(raw)
    tree = read(TREE)
    if tree["sha"] != REVISION or tree["truncated"]:
        raise ValueError("Incomplete pinned producer inventory")
    blobs = [entry for entry in tree["tree"] if entry["type"] == "blob"]
    rows = {row["path"]: row for row in blobs}
    if len(rows) != len(blobs) or any(row["mode"] not in ("100644", "100755") for row in blobs):
        raise ValueError("Unexpected release tree")
    for name in ("LICENSE.txt", METADATA):
        acquire(rows[name], SOURCE / PurePosixPath(name).name, 200000, online)
    return rows


def recordings(rows):
    index = {}
    for name, row in rows.items():
        if not name.endswith(".wav"):
            continue
        match = WAVE.fullmatch(name)
        if not match or not re.fullmatch("[a-f0-9]{40}", row["sha"]) or not 400000 <= row["size"] <= 2_000_000:
            raise ValueError("Unrecognized public recording")
        directory, speaker, instruction, variant = match.groups()
        if directory != f"{speaker[:5]}0{int(speaker[5:])}":
            raise ValueError("Folder and speaker tokens disagree")
        code = int(instruction)
        stem = PurePosixPath(name).stem
        split = "eval" if code in AUTHOR_SPLIT else "train"
        if f"data/gold_label_txt/{split}/{stem}.txt" not in rows or f"data/text_grid_files/{stem}.TextGrid" not in rows:
            raise ValueError("Missing author cross-reference")
        index[speaker, code, int(variant)] = row
    speakers = {key[0] for key in index}
    expected = {(s, i, v) for s in speakers for i in range(1, 36) for v in (1, 2)}
    if len(speakers) != 22 or set(index) != expected or len({r["sha"] for r in index.values()}) != 1540:
        raise ValueError("Missing, duplicate or cross-speaker recording")
    return index


def catalog(online=False):
    rows = published(online)
    records = read(SOURCE / PurePosixPath(METADATA).name)
    inputs = {r["id"]: r["instruction"] for r in records}
    if set(inputs) != set(range(1, 36)) or len(records) != 35 or len({words(t) for t in inputs.values()}) != 35:
        raise ValueError("Repeated or missing instruction")
    index = recordings(rows)
    speakers = sorted({s for s, _, _ in index})
    hold, reserved = partition(inputs, speakers)
    matrix = defaultdict(list)
    for (s, i, v), row in sorted(index.items()):
        matrix[section(s in reserved, i in hold)].append((s, i, v, row["sha"]))
    summary = {
        "dataset": "IUDvPP", "authors": ["David Sasu", "Benedict Quartey", "Kweku Andoh Yamoah", "Natalie Schluter"],
        "paper": "https://www.isca-archive.org/interspeech_2025/sasu25b_interspeech.html",
        "repository": f"https://github.com/{PROJECT}/tree/{REVISION}", "revision": REVISION,
        "license": {"notice": f"https://github.com/{PROJECT}/blob/{REVISION}/LICENSE.txt",
                    "project": "MIT", "distinct_data_notice_found": False, "redistribute_recordings": False},
        "index": stamp({k: [r["sha"], r["size"]] for k, r in rows.items()}),
        "method": {k: sha(Path(__file__).with_name(k)) for k in ("__init__.py", "catalog.py")},
        "source_words": stamp(inputs), "instructions": len(inputs), "speakers": len(speakers),
        "number_of_recordings": len(index), "wave_bytes": sum(row["size"] for row in index.values()),
        "author_eval_instruction_count": len(AUTHOR_SPLIT),
        "author_eval_excluded_from_fit": set(AUTHOR_SPLIT) <= hold,
        "family_rule": "remove_initial_verb_and_articles_collapse_content_runs_retain_prepositions_and_conjunctions",
        "strata": {
            key: {
                "pairs": len(group) // 2, "speakers": len({s for s, i, v, w in group}),
                "instructions": len({i for s, i, v, w in group}),
                "families": len({template(inputs[i]) for s, i, v, w in group}), "assignment": stamp(group),
            } for key, group in matrix.items()
        },
        "inspected_before_split_lock": [
            "release_and_paper_metadata", "file_counts_sizes_and_hash_multiplicities", "utterance_structure",
            "fit_only_candidate_text", "two_fit_word_annotation_files", "one_fit_wave_header",
        ],
    }
    return summary, rows, matrix, inputs


def bound():
    report, rows, matrix, inputs = catalog()
    if report != read(SPLIT):
        raise ValueError("Source or split changed")
    return rows, matrix, inputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("freeze", "verify"))
    parser.add_argument("--online", action="store_true")
    args = parser.parse_args()
    result = catalog(args.online)[0]
    if args.stage == "verify":
        if read(SPLIT) != result:
            raise ValueError("Split changed")
    else:
        save(SPLIT, result)
    print(sha(SPLIT), {k: v["pairs"] for k, v in result["strata"].items()})


if __name__ == "__main__":
    main()
