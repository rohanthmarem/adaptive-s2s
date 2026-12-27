from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
import re
import struct
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "out/reasoning_contrast"
RESULTS = ROOT / "experiments/reasoning"
ID = "{http://nite.sourceforge.net/}id"


def key(text):
    return hashlib.sha256(text.encode()).hexdigest()


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def controlled(stored):
    rows = json.loads((SOURCE / "context_scores.json").read_text())
    ids = {
        json.loads(v)["id"]
        for v in (SOURCE / "targets.jsonl").read_text().splitlines()
        if json.loads(v)["part"] == "test"
    }
    groups = defaultdict(dict)
    with (SOURCE / "trials.tsv").open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            k = key(
                "context/observation/"
                + "/".join(row[v] for v in ("participant", "item", "trial"))
            )
            if k in ids:
                groups[row["participant"], row["item"]][row["context"]] = rows[k]
    positive = [v["Alternative"] for v in groups.values()]
    ordinary = [v["NoAlternative"] for v in groups.values()]
    new = [v["New"] for v in groups.values()]
    assert len(positive) == stored["triples"]
    for name in ("sound", "joint", "text", "duration"):
        wins = sum(a[name] > b[name] for a, b in zip(positive, ordinary))
        assert wins == stored["context_rank"][name]["wins"]
        pairs = sum(a[name] > 0 > b[name] for a, b in zip(positive, ordinary))
        assert pairs == stored["reply"][name]["default"]["strict_pair"]
        for pool, metric in [(ordinary, "false_compatible"), (new, "false_new")]:
            assert (
                sum(v[name] > 0 for v in pool)
                == stored["reply"][name]["default"][metric]
            )
    return len(ids)


def array(archive, field):
    with archive.open(field + ".npy") as stream:
        assert stream.read(8) == b"\x93NUMPY\x01\x00"
        header = ast.literal_eval(
            stream.read(int.from_bytes(stream.read(2), "little")).decode()
        )
        assert not header["fortran_order"]
        return header, stream.read()


def raw_ticks(path):
    with ZipFile(path) as archive:
        spec, columns = array(archive, "arms")
        width = int(spec["descr"].removeprefix("<U"))
        columns = columns.decode("utf-32-le")
        names = [
            columns[i : i + width].rstrip("\0") for i in range(0, len(columns), width)
        ]
        rec, data = array(archive, "values")
        ids, raw = array(archive, "names")
        assert rec["descr"] == "<f8" and ids["descr"] == "|S64"
        ticks = {
            raw[64 * i : 64 * (i + 1)].decode(): row[names.index("ticks")]
            for i, row in enumerate(struct.iter_unpack(f"<{len(names)}d", data))
        }
        assert rec["shape"] == (len(ticks), len(names))
        return ticks


def canonical(x):
    return x is not None and x.tag == "w" and not x.get("punc")


def linked(node, inventory):
    result = set()
    for child in node.iter("{http://nite.sourceforge.net/}child"):
        bounds = re.findall(r"id\((.*?)\)", child.get("href"))
        result.update(range(inventory[bounds[0]], inventory[bounds[-1]] + 1))
    return result


def kind(event):
    return event.find("*[@role='dsfl-type']").get("href").split("_")[-1].rstrip(")")


def spontaneous(stored, lock):
    count = Counter()
    with ZipFile(ROOT / "data/conversation/ami_public_manual_1.6.2.zip") as archive:
        for team, prefix in (
            ("team_20", "TS3005"),
            ("team_28", "TS3006"),
            ("team_29", "TS3007"),
        ):
            path = SOURCE / (team + ".npz")
            assert sha256(path) == lock["held_ami"][team]["sha256"]
            tick = raw_ticks(path)
            count["predictions"] += len(tick)
            clean = defaultdict(list)
            changes = []
            seen = set()
            for session in "abcd":
                for actor in "ABCD":
                    stem = prefix + session + "." + actor
                    nodes = list(
                        ElementTree.fromstring(
                            archive.read("words/" + stem + ".words.xml")
                        )
                    )
                    ids = {node.get(ID): i for i, node in enumerate(nodes)}
                    lexical = [i for i, t in enumerate(nodes) if canonical(t)]
                    gold = ElementTree.fromstring(
                        archive.read("disfluency/" + stem + ".disfluency.xml")
                    )
                    blocked = linked(gold, ids)
                    for n, i in enumerate(lexical):
                        word = nodes[i]
                        k = word.get(ID)
                        hashed = key(k)
                        if hashed not in tick:
                            continue
                        seen.add(hashed)
                        if any(i in blocked for i in lexical[max(n - 2, 0) : n + 3]):
                            continue
                        clean[actor, word.text.casefold()].append(
                            (session, float(word.get("starttime")), k)
                        )
                        count["ordinary"] += 1
                        count["spurious"] += int(tick[hashed] > math.log(4))
                    for event in gold.iter("dsfl"):
                        if kind(event) != "13":
                            continue
                        parts = {
                            kind(c): sorted(
                                i for i in linked(c, ids) if canonical(nodes[i])
                            )
                            for c in event.findall("dsfl")
                        }
                        old, new = parts.get("19", []), parts.get("18", [])
                        if not old or not new or old[-1] >= new[0]:
                            continue
                        if any(
                            nodes[i].get("trunc")
                            or nodes[i].get("mispronounced")
                            or not re.fullmatch(
                                "[a-z]+(?:'[a-z]+)?", nodes[i].text or "", re.IGNORECASE
                            )
                            for i in old + new
                        ):
                            continue
                        a, b = [
                            [nodes[i].text.casefold() for i in part]
                            for part in (old, new)
                        ]
                        candidates = [
                            idx for idx, word in enumerate(b) if word not in a
                        ]
                        if len(candidates) != 1 or not set(a) - set(b):
                            continue
                        index = candidates[0]
                        word = nodes[new[index]]
                        focal = word.get(ID)
                        if key(focal) not in tick:
                            continue
                        changes.append(
                            (
                                focal,
                                session,
                                float(word.get("starttime")),
                                actor,
                                b[index],
                            )
                        )
                        count["targets"] += 1
                        count["hit"] += int(tick[key(focal)] > math.log(4))
                        adjacent = [
                            j
                            for j in range(len(new))
                            if abs(index - j) == 1
                            and a.count(b[j]) == b.count(b[j]) == 1
                        ]
                        if not adjacent:
                            continue
                        j = min(adjacent, key=lambda i: key(nodes[new[i]].get(ID)))
                        other = key(nodes[new[j]].get(ID))
                        if other not in tick:
                            continue
                        count["choices"] += 1
                        count["ticks_correct"] += int(tick[key(focal)] > tick[other])
                        count["last_correct"] += int(index > j)
            assert seen == tick.keys()
            used = set()
            for focal, s, t, actor, word in sorted(
                changes, key=lambda v: key("target/" + v[0])
            ):
                choices = [
                    other
                    for session, time, other in clean[actor, word]
                    if other not in used and (s != session or abs(time - t) >= 2 - 1e-8)
                ]
                if choices:
                    selected = min(
                        choices, key=lambda other: key("neutral/" + focal + "/" + other)
                    )
                    used.add(selected)
                    count["pairs"] += 1
                    count["ranked"] += int(tick[key(focal)] > tick[key(selected)])
    metrics = stored["safety"]["triggers"]["ticks"]
    assert count["ranked"] == stored["same_word"]["rank"]["ticks"]["wins"]
    assert count["pairs"] == stored["same_word"]["rank"]["ticks"]["n"]
    assert count["choices"] == stored["ask"]["n"]
    assert count["last_correct"] == stored["ask"]["always_last_correct"]
    assert count["ticks_correct"] == stored["ask"]["arms"]["ticks"]["strict_forced"]
    assert (
        count["hit"] == metrics["changed"][1]
        and count["spurious"] == metrics["ordinary"][1]
    )
    assert (
        count["targets"] == stored["inventory"]["changed"]
        and count["ordinary"] == stored["inventory"]["ordinary"]
    )
    return dict(count)


def verify():
    if not __debug__:
        raise RuntimeError("Cannot verify results with assertions disabled")
    output = json.loads((RESULTS / "contrast_results.json").read_text())
    lockfile = RESULTS / "contrast_lock.json"
    assert sha256(lockfile) == output["lock_sha256"]
    lock = json.loads(lockfile.read_text())
    assert sha256(SOURCE / "context_scores.json") == lock["held_context"]
    print(
        json.dumps(
            {
                "prosodylab": controlled(output["prosodylab"]["test"]),
                "ami": spontaneous(output["ami"], lock),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    verify()
