import argparse
import hashlib
import json
import os
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


PLAN = Path(__file__).resolve().parents[1] / "experiments/encoder_v6/expressive_pairs_plan.json"
SPEC = json.loads(PLAN.read_bytes())
ACTORS = tuple(SPEC["speakers"])
PANELS = SPEC["panels"]
TARGETS = set(PANELS["extended"])
OTHER = {
    "enunciated", "laughing", "whisper", "default_emphasis", "default_essentials",
    "default_longform", "narration_longform", "narration", "singing",
}
IDENTIFIER = re.compile(r"(ex0[1-4])_([a-z]+(?:_[a-z]+)*)_[0-9]{5}")
MARKUP = re.compile(r"[*<>{}\[\]]")


@dataclass(frozen=True, slots=True)
class Group:
    actor: str
    text_sha256: str
    family: str
    recordings: tuple[str, ...]


def verified_transcripts(path, source):
    size = source["bytes"]
    if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
        raise ValueError("Expected the pinned transcript file and byte count")
    with path.open("rb") as stream:
        data = stream.read(size + 1)
    header = f"blob {size}\0".encode()
    blob = hashlib.sha1(header + data, usedforsecurity=False).hexdigest()
    if len(data) != size or blob != source["git_blob"]:
        raise ValueError("Transcript Git blob mismatch")
    return data


def lexical_key(text):
    folded = unicodedata.normalize("NFKD", text.casefold())
    return "".join(char for char in folded if char.isalnum())


def collect(lines):
    seen = set()
    takes = defaultdict(dict)
    by_style, excluded = Counter(), Counter()
    for number, line in enumerate(lines, 1):
        uid, separator, text = line.partition("\t")
        match = IDENTIFIER.fullmatch(uid)
        if not match or not separator or "\t" in text or not text.strip():
            raise ValueError(f"Malformed transcription at line {number}")
        actor, style = match.groups()
        if uid in seen:
            raise ValueError(f"Repeated recording ID at line {number}")
        seen.add(uid)
        by_style[style] += 1
        if style in OTHER:
            excluded["other_style_or_substyle"] += 1
            continue
        if style not in TARGETS:
            raise ValueError(f"Unknown reading style at line {number}")
        text = text.strip()
        if MARKUP.search(text) or not lexical_key(text):
            excluded["marked_or_nonlexical"] += 1
            continue
        readings = takes[actor, text]
        readings[style] = None if style in readings else uid
    return takes, {"rows": len(seen), "styles": by_style, "excluded_rows": excluded}


def matched(takes, styles):
    groups = []
    required = set(styles)
    counts = Counter()
    for (actor, text), readings in takes.items():
        if required.isdisjoint(readings):
            continue
        counts["candidates"] += 1
        if any(style not in readings for style in styles):
            counts["missing"] += 1
        elif any(readings[style] is None for style in styles):
            counts["ambiguous"] += 1
        else:
            recordings = tuple(readings[style] for style in styles)
            digest = hashlib.sha256(text.encode()).hexdigest()
            groups.append(Group(actor, digest, lexical_key(text), recordings))
    groups.sort(key=lambda group: group.recordings)
    return groups, counts


def fold(groups, actor):
    if actor not in ACTORS:
        raise ValueError("Unknown held speaker")
    held = [group for group in groups if group.actor == actor]
    forbidden = {group.family for group in held}
    train = [g for g in groups if g.actor != actor and g.family not in forbidden]
    return train, held


def fingerprint(groups):
    digest = hashlib.sha256()
    for group in groups:
        digest.update("\t".join((group.actor, group.text_sha256, *group.recordings)).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def summarize(takes, styles):
    groups, counts = matched(takes, styles)
    folds = {}
    for actor in ACTORS:
        train, held = fold(groups, actor)
        folds[actor] = {
            "train": len(train),
            "train_actors": len({g.actor for g in train}),
            "held": len(held),
            "purged": len(groups) - len(train) - len(held),
            "train_sha256": fingerprint(train),
            "held_sha256": fingerprint(held),
        }
    return {
        "styles": styles,
        "candidate_groups": counts["candidates"],
        "missing_style": counts["missing"],
        "ambiguous_complete": counts["ambiguous"],
        "groups": len(groups),
        "clips": len(groups) * len(styles),
        "groups_sha256": fingerprint(groups),
        "folds": folds,
        "four_folds_available": all(f["held"] > 0 and f["train_actors"] == 3 for f in folds.values()),
    }


def census(path):
    data = verified_transcripts(path, SPEC["transcripts"])
    takes, rows = collect(data.decode("utf-8").splitlines())
    return {
        "plan_sha256": hashlib.sha256(PLAN.read_bytes()).hexdigest(),
        "transcripts_sha256": hashlib.sha256(data).hexdigest(),
        "revision": SPEC["transcripts"]["revision"],
        "metadata": rows,
        "panels": {name: summarize(takes, styles) for name, styles in PANELS.items()},
        "audio_verified": False,
    }


def hub_cache():
    base = Path(os.getenv("XDG_CACHE_HOME", "~/.cache")).expanduser()
    home = Path(os.getenv("HF_HOME", base / "huggingface")).expanduser()
    default = os.getenv("HUGGINGFACE_HUB_CACHE", home / "hub")
    hub = Path(os.getenv("HF_HUB_CACHE", default)).expanduser()
    return hub / ("datasets--" + SPEC["parquet"]["repo"].replace("/", "--"))


def available(index, sha, directory):
    name = f"train-{index:05d}-of-00012.parquet"
    if directory is None:
        repo = hub_cache()
        paths = [repo / "blobs" / sha, repo / "snapshots" / SPEC["parquet"]["revision"] / "read" / name]
    else:
        paths = [directory / name, directory / sha, directory / f"speech_{index}.parquet"]
    return next((path for path in paths if path.is_file()), None)


def inventory(directory, verify):
    source = SPEC["parquet"]
    verified_bytes = 0
    records = []
    for index, sha in enumerate(source["sha256"]):
        path = available(index, sha, directory)
        state, size = "missing", 0
        if path is not None:
            size = path.stat().st_size
            state = "unchecked"
            if verify:
                if not 0 < size < 1024**3:
                    raise ValueError(f"Invalid shard size at {index}")
                with path.open("rb") as stream:
                    actual = hashlib.file_digest(stream, "sha256").hexdigest()
                if actual != sha:
                    raise ValueError(f"Unverified or sparse shard at {index}")
                state = "verified"
                verified_bytes += size
        records.append({"shard": index, "bytes": size, "state": state})
    complete = all(row["state"] == "verified" for row in records)
    remaining = source["total_bytes"] - verified_bytes
    if remaining < 0 or (complete and remaining):
        raise ValueError("Unexpected total shard size")
    return {
        "revision": source["revision"],
        "shards": records,
        "verified_bytes": verified_bytes,
        "bytes_not_verified": remaining,
        "all_verified": complete,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Offline Expresso source and population checks")
    commands = parser.add_subparsers(dest="command", required=True)
    metadata = commands.add_parser("census", help="Authenticate and count all parallel short readings")
    metadata.add_argument("transcripts", type=Path)
    shards = commands.add_parser("inventory", help="Locate cached read shards without reading row data")
    shards.add_argument("--directory", type=Path, help="Read folder or blob cache, defaults to the HF Hub cache")
    shards.add_argument("--verify", action="store_true", help="Stream SHA-256 of each available shard")
    args = parser.parse_args(argv)
    if args.command == "census":
        result = census(args.transcripts)
    else:
        result = inventory(args.directory, args.verify)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
