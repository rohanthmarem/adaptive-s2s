import hashlib
import json
import re
from collections import Counter
from difflib import SequenceMatcher
from itertools import product
from pathlib import Path
from typing import NamedTuple

import numpy as np

from scripts import v6_language_data as previous
from scripts.v6_cache import digest

PROTOCOL = Path("experiments/encoder_v6/surrey_plan.json")
PLAN = json.loads(PROTOCOL.read_bytes())
ROOT = Path("out/encoder_v6/surrey")
LOCK = PROTOCOL.with_name("surrey_predictions.json")
RESULT = PROTOCOL.with_name("surrey_test.json")
CLASSES = list(PLAN["classes"])
ACTORS = PLAN["speakers"]
COMMON = PLAN["structure"]["common"]


class Key(NamedTuple):
    actor: int
    label: int
    ordinal: int


def identify(row):
    match = re.fullmatch(r"([A-Z]{2})_([a-z]{1,2})(\d\d)\.wav", row["file"])
    if match is None:
        raise ValueError("Invalid filename")
    who, code, idx = match.groups()
    if who not in ACTORS or PLAN["classes"].get(code) != row["emotion"] or code not in CLASSES:
        raise ValueError("Unknown actor or inconsistent delivery")
    return Key(ACTORS.index(who), CLASSES.index(code), int(idx))


def expected():
    return [
        Key(s, c, j)
        for s, c in product(range(len(ACTORS)), range(len(CLASSES)))
        for j in range(1, 1 + PLAN["structure"]["neutral" if CLASSES[c] == "n" else "each_emotion"])
    ]


def tokens(text):
    words = tuple(re.findall("[a-z0-9]+", text.casefold())) if isinstance(text, str) else ()
    if not words:
        raise ValueError("Missing text for prompt audit")
    return words


def blocks(keys):
    owners = {(k.actor, k.ordinal, k.label): i for i, k in enumerate(keys) if k.ordinal in COMMON}
    if len(owners) != PLAN["structure"]["shared_clips"] or len(owners) != sum(
        k.ordinal in COMMON for k in keys
    ):
        raise ValueError("Incomplete or duplicated shared block")
    try:
        return np.array(
            [
                [owners[a, j, c] for c in range(len(CLASSES))]
                for a, j in product(range(len(ACTORS)), COMMON)
            ]
        )
    except KeyError as exc:
        raise ValueError("Unbalanced actor by line by class") from exc


def lexical_check(words, keys):
    groups = [
        [text for text, key in zip(words, keys, strict=True) if key.ordinal == i] for i in COMMON
    ]
    representative = [Counter(group).most_common(1)[0][0] for group in groups]
    if len(set(representative)) != len(groups):
        raise ValueError("Different ordinals contain the same prompt")
    support = []
    for idx, group in enumerate(groups):
        matches = 0
        for sample in group:
            scores = [
                SequenceMatcher(None, sample, r, autojunk=False).ratio() for r in representative
            ]
            matches += int(scores[idx] > max([0.5, *scores[:idx], *scores[idx + 1 :]]))
        if matches <= len(group) / 2:
            raise ValueError("Common prompt lost its lexical majority")
        support.append(matches)
    for idx, k in enumerate(PLAN["structure"]["neutral_common_reprises"]):
        extra = [text for text, key in zip(words, keys, strict=True) if key.ordinal == k]
        if len(extra) != len(ACTORS) or not all(
            SequenceMatcher(None, line, representative[idx], autojunk=False).ratio() > 0.5
            for line in extra
        ):
            raise ValueError("Neutral reprise does not match source ordinal")
    repeated = set().union(*(set(g) for g in groups))
    if any(
        text in repeated
        for text, key in zip(words, keys, strict=True)
        if key.ordinal not in COMMON + PLAN["structure"]["neutral_common_reprises"]
    ):
        raise ValueError("Common transcript reappears outside excluded ordinals")
    return support


def inventory(rows):
    pairs = sorted((identify(r), tokens(r["transcription"])) for r in rows)
    keys = [key for key, _ in pairs]
    if keys != expected() or len(keys) != PLAN["rows"]:
        raise ValueError("Incorrect speaker, class or prompt multiplicity")
    return keys, {
        "actors": len(ACTORS),
        "shared": int(blocks(keys).size),
        "clips": len(keys),
        "prompts": lexical_check([t for _, t in pairs], keys),
        "class_counts": np.bincount([k.label for k in keys]).tolist(),
        "keys_sha": hashlib.sha256(json.dumps(keys).encode()).hexdigest(),
    }


def source():
    src = PLAN["sources"]
    root = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / ("datasets--" + src["mirror"].replace("/", "--"))
    )
    path = root / "snapshots" / src["rev"] / src["file"]
    if path.stat().st_size != src["size"] or digest(path) != src["sha"]:
        raise ValueError("Unexpected local SAVEE archive")
    return path


def checked():
    import pyarrow.parquet as pq

    table = pq.ParquetFile(source()).read(
        columns=["file", "emotion", "transcription"], use_threads=False
    )
    return inventory(table.to_pylist())


def cuts(keys, mode, repeat):
    if mode not in PLAN["protocols"] or not 0 <= repeat < len(PLAN["seeds"]) or keys != expected():
        raise ValueError("Unknown protocol or altered order")
    actors = np.array([key.actor for key in keys])
    if mode == "clip":
        yield from previous.folds(actors, PLAN["seeds"][repeat], "clip")
        return
    skip = {
        "speaker": [],
        "matched": PLAN["structure"]["matched_drop"]
        + PLAN["structure"]["neutral_matched_reprises"],
        "unseen": COMMON + PLAN["structure"]["neutral_common_reprises"],
    }[mode]
    usable = ~np.isin([key.ordinal for key in keys], skip)
    for actor in range(len(ACTORS)):
        valid = (actor + 1 + repeat) % len(ACTORS)
        yield (
            np.flatnonzero(usable & (actors != actor) & (actors != valid)),
            np.flatnonzero(usable & (actors == valid)),
            np.flatnonzero(actors == actor),
        )


if __name__ == "__main__":
    print(checked()[1])
