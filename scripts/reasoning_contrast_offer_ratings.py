from __future__ import annotations

import csv
import hashlib
import io
import re
import zipfile
from collections import Counter, defaultdict
from itertools import product
from statistics import mean

from reasoning_contrast_offer import CACHE, checked
from reasoning_contrast_offer_source import RATINGS

PARTITIONS = {
    "train": ("f", ("bazin", "bivan", "bodou"), slice(0, 12)),
    "development": ("f", ("dejon",), slice(12, 21)),
    "hold": ("m", ("dobue", "vagio", "vevon", "vizou"), slice(21, 36)),
}
AUDITORS = slice(36, 51)
CONDITIONS = ("confident", "doubt")


def panels():
    checked(CACHE / "validation_data_EN.zip", RATINGS)
    listeners = {}
    excluded = 0
    with zipfile.ZipFile(CACHE / "validation_data_EN.zip") as archive:
        for name in archive.namelist():
            if not name.startswith("validation_data_EN/") or not name.endswith(".csv"):
                continue
            with archive.open(name) as file:
                rows = list(
                    csv.DictReader(io.TextIOWrapper(file, encoding="utf-8-sig"))
                )
            if len(rows) != 384:
                excluded += 1
                continue
            if len({row["Nbr"] for row in rows}) != 1 or [
                int(row["TrialNo"]) for row in rows
            ] != list(range(1, 385)):
                raise ValueError("Unexpected listener or repetition order")
            key = hashlib.sha256(("offer-pilot:" + rows[0]["Nbr"]).encode()).hexdigest()
            if key in listeners:
                raise ValueError("Repeated listener")
            ratings = defaultdict(list)
            for row in rows:
                if row["Prosody"] not in CONDITIONS:
                    continue
                file = row["Audio file"]
                match = re.search(r"_norm_([a-z]+)_([fm])\.", file)
                prefix = "gain_" + row["Gain"] + "_Arche_" + row["Prosody"] + "_"
                score = int(row["Answer"])
                if not match or not file.startswith(prefix) or not 1 <= score <= 7:
                    raise ValueError("Unexpected rating")
                item = (match[2], match[1], int(row["Gain"]), row["Prosody"])
                ratings[item].append(score)
            if len(ratings) != 96 or set(map(len, ratings.values())) != {2}:
                raise ValueError("Incomplete condition crossing")
            listeners[key] = dict(ratings)
    if (len(listeners), excluded) != (51, 4):
        raise ValueError("Incorrect listener count")
    return [listeners[key] for key in sorted(listeners)]


def estimates(panel, item, group):
    subset = panel[group * 3 : group * 3 + 3]
    return {
        "single": subset[0][item][0],
        "three": mean(person[item][0] for person in subset),
        "panel": mean(value for person in panel for value in person[item]),
    }


def samples(split, listeners):
    voice, words, ids = PARTITIONS[split]
    panel = listeners[ids]
    judges = listeners[AUDITORS]
    units = list(product(words, range(1, 4)))
    for i in range(100000):
        word, gain = units[i % len(units)]
        group = (i // len(units)) % (len(panel) // 3)
        key = (voice, word, gain)
        states = {}
        for condition in CONDITIONS:
            item = (*key, condition)
            states[condition] = {
                "measurements": estimates(panel, item, group),
                "judgment": mean(value for judge in judges for value in judge[item]),
            }
        yield {"stimulus": key, "group": group, "states": states}


def concordance(listeners):
    totals = {}
    for name, members in [("all", listeners), ("independent", listeners[AUDITORS])]:
        stats = Counter()
        items = sorted({k[:3] for k in listeners[0]})
        for key in items:
            margins = []
            for person in members:
                delta = mean(person[(*key, "confident")]) - mean(
                    person[(*key, "doubt")]
                )
                stats[
                    "ordered" if delta > 0 else "inverted" if delta < 0 else "tie"
                ] += 1
                margins.append(delta)
            stats["pairs"] += 1
            stats["panel_ordered"] += int(mean(margins) > 0)
            stats["panel_tied"] += int(mean(margins) == 0)
        totals[name] = {"listeners": len(members), **stats}
    return totals
