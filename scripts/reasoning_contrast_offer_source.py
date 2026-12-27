from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from reasoning_contrast_offer import CACHE, checked, digest, write

SGD = Path("out/policy/grounding/sgd/train")
RELEASE = "18dfaca01754bd78ea806c6e5040e8ee32906e280e4d036d92bc474978a6efc7"
RATINGS = "9dad80454c6aa5ff0f45cf69393322761f9e290909d0da07c5fc2f2abc31ecc3"
PREVIEW = {
    "1_00000",
    "12_00061",
    "15_00119",
    "22_00000",
    "25_00074",
    "34_00004",
    "45_00076",
}


def dialogues(path, release):
    state = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as file:
        head = file.read(1)
        if head != b"[":
            raise ValueError("Expected a dialogue array")
        state.update(head)
        rest = b""
        while data := file.read(65536):
            state.update(data)
            *rows, rest = (rest + data).split(b"\n  },\n")
            for raw in rows:
                yield json.loads(raw + b"}")
            if len(rest) > 512 * 1024:
                raise ValueError("Unexpected layout in pinned dialogue file")
        if not rest.rstrip().endswith(b"]"):
            raise ValueError("Truncated dialogue file")
        yield json.loads(rest.rstrip()[:-1])
    release.update(state.hexdigest().encode())


def shape(value):
    return " ".join(re.findall(r"\w+", value.casefold()))


def user_followup(turn):
    if not turn or turn["speaker"] != "USER":
        return None
    active = sorted({a["act"] for f in turn["frames"] for a in f["actions"]})
    if not active:
        return None
    return {"text": turn["utterance"], "acts": active}


def card(turn):
    if turn["speaker"] != "SYSTEM" or len(turn["frames"]) != 1:
        return None
    frame = turn["frames"][0]
    acts = [a for a in frame["actions"] if a["act"] != "INFORM_COUNT"]
    kinds = {a["act"] for a in acts}
    if kinds not in ({"OFFER"}, {"CONFIRM"}):
        return None
    spans = sorted(frame["slots"], key=lambda item: item["start"])
    keys = {s["slot"] for s in spans}
    if len(spans) != 2 or len(keys) != 2 or len({a["slot"] for a in acts}) != len(acts):
        return None
    if any(len(a["values"]) != 1 or len(a["canonical_values"]) != 1 for a in acts):
        return None
    slots = {a["slot"]: a for a in acts}
    text = turn["utterance"]
    terms = []
    end = 0
    for span in spans:
        start, stop, key = span["start"], span["exclusive_end"], span["slot"]
        if not end <= start < stop <= len(text) or key not in slots:
            return None
        literal = text[start:stop]
        action = slots[key]
        canonical = action["canonical_values"][0]
        if (
            not shape(canonical)
            or not shape(literal)
            or shape(literal) != shape(action["values"][0])
        ):
            return None
        terms.append(
            {
                "key": key,
                "start": start,
                "stop": stop,
                "value": literal,
                "canonical": canonical,
            }
        )
        end = stop
    if len({shape(term["value"]) for term in terms}) < 2:
        return None
    return {
        "service": frame["service"],
        "act": acts[0]["act"],
        "text": text,
        "terms": sorted(terms, key=lambda s: s["key"]),
        "extras": {
            a["slot"]: a["canonical_values"][0] for a in acts if a["slot"] not in keys
        },
        "count": [
            a["canonical_values"]
            for a in frame["actions"]
            if a["act"] == "INFORM_COUNT"
        ],
    }


def candidates(stats):
    release = hashlib.sha256()
    names = set()
    for number in range(1, 128):
        path = SGD / f"dialogues_{number:03}.json"
        for dialogue in dialogues(path, release):
            name = dialogue["dialogue_id"]
            if name in names:
                raise ValueError("Repeated dialogue")
            names.add(name)
            stats["dialogues"] += 1
            if name in PREVIEW:
                stats["excluded_preview"] += 1
                continue
            if any(
                a["act"] == "REQUEST"
                for turn in dialogue["turns"]
                if turn["speaker"] == "USER"
                for frame in turn["frames"]
                for a in frame["actions"]
            ):
                stats["excluded_user_request"] += 1
                continue
            found = False
            for i, turn in enumerate(dialogue["turns"]):
                if row := card(turn):
                    found = True
                    stats[row["act"]] += 1
                    next_turn = dialogue["turns"][i + 1 : i + 2]
                    yield row | {
                        "dialogue": name,
                        "index": i,
                        "followup": user_followup(next_turn[0]) if next_turn else None,
                    }
            stats["with_card" if found else "no_eligible_card"] += 1
    if release.hexdigest() != RELEASE:
        raise ValueError("Incorrect Schema-Guided Dialogue training split")


def collect():
    stats = Counter()
    source = CACHE / "cards.jsonl"
    archive = checked(CACHE / "validation_data_EN.zip", RATINGS)
    write(source, candidates(stats), lines=True)
    counts = Counter()
    terms = defaultdict(list)
    with source.open() as rows:
        for row in map(json.loads, rows):
            key = " ".join(
                [row["act"], row["service"], *(term["key"] for term in row["terms"])]
            )
            counts[key] += 1
            terms[key].append(tuple(t["canonical"] for t in row["terms"]))
    result = {
        "source": digest(source),
        "ratings": digest(archive),
        "counts": stats,
        "cards": {},
    }
    for key, n in counts.most_common():
        edges = set(terms[key])
        sides = [Counter(t[i] for t in edges) for i in range(2)]
        corners = sum(all(sides[i][t[i]] > 1 for i in range(2)) for t in edges)
        result["cards"][key] = {"n": n, "corners": corners}
    write(CACHE / "inventory.json", result)
    print(stats)
