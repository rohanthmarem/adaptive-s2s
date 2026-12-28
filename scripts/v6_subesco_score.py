import argparse
import json
import re
import zipfile
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from scipy.special import log_softmax

from scripts import v6_affect_depth_score as affect
from scripts import v6_listener_score as reference
from scripts import v6_subesco as data
from scripts import v6_subesco_predict as inference
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

SPEC = data.SPEC
LABELS = data.ROOT / "phase1.xlsx"
AUDIT = data.PLAN.with_name("subesco_listener_panel.json")
RESULT = data.PLAN.with_name("subesco_test.json")
SOURCE = "https://journals.plos.org/plosone/article/file?type=supplementary&id=10.1371/journal.pone.0250173.s001"
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def match(keys, rows):
    position = {item.key: i for i, item in enumerate(keys)}
    if len(position) != len(keys) or len(rows) != 2 * len(keys):
        raise ValueError("Expected two responses per distinct recording")
    seen = defaultdict(set)
    people = {}
    votes = np.zeros((len(keys), 7))
    for item, rater, gender, label in rows:
        if (
            item.key not in position
            or gender not in {"F", "M"}
            or not rater
            or gender in seen[item.key]
            or people.setdefault(rater, gender) != gender
            or not 0 <= label < 7
        ):
            raise ValueError("Duplicate, missing, or mismatched listener data")
        seen[item.key].add(gender)
        votes[position[item.key], label] += 0.5
    if not np.all(votes.sum(1) == 1):
        raise ValueError("Missing listeners")
    return votes


def download():
    import requests

    inference.verified()
    if LABELS.exists():
        return
    part = LABELS.with_suffix(".partial")
    with requests.get(SOURCE, stream=True, timeout=(7, 25)) as reply:
        reply.raise_for_status()
        with part.open("wb") as out:
            for chunk in reply.iter_content(128 * 1024):
                if out.tell() + len(chunk) > 32 * 1024 * 1024:
                    raise ValueError("Oversized vote table")
                out.write(chunk)
    if not zipfile.is_zipfile(part):
        raise ValueError("Expected the published XLSX file")
    part.replace(LABELS)
    print(digest(LABELS), LABELS.stat().st_size)


def worksheet(path):
    with zipfile.ZipFile(path) as archive:
        tables = [
            n for n in archive.namelist() if re.fullmatch(r"xl/worksheets/sheet[0-9]+\.xml", n)
        ]
        if not tables or sum(x.file_size for x in archive.infolist()) > 96 * 1024 * 1024:
            raise ValueError("Unsupported spreadsheet")
        shared = []
        if "xl/sharedStrings.xml" in archive.namelist():
            shared = [
                "".join(t.text or "" for t in x.iter(NS + "t"))
                for x in ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
            ]
        for table in sorted(tables):
            with archive.open(table) as source:
                for _, row in ElementTree.iterparse(source, events=("end",)):
                    if row.tag != NS + "row":
                        continue
                    values = {}
                    for c in row.iter(NS + "c"):
                        key = c.attrib["r"].rstrip("0123456789")
                        kind = c.get("t")
                        if c.find(NS + "f") is not None:
                            raise ValueError("Unexpected formula in vote data")
                        value = c.findtext(NS + "v") or ""
                        if kind == "s":
                            value = shared[int(value)]
                        elif kind == "inlineStr":
                            value = "".join(t.text or "" for t in c.iter(NS + "t"))
                        if value.strip():
                            values[key] = value.strip()
                    if values:
                        yield table, values
                    row.clear()


def normalize(value):
    return re.sub("[^a-z0-9]", "", value.lower())


def records(path):
    fields = {
        "file": {"filename", "stimulus", "file", "audiofilename", "audiofile"},
        "rater": {"raterid", "evaluatorid", "listenerid", "rater"},
        "sex": {"ratergender", "genderofrater", "evaluatorgender", "listenergender"},
        "intended": {"audioemotion", "intendedemotion", "expressedemotion", "targetemotion"},
        "heard": {"ratedemotion", "perceivedemotion", "response", "recognizedemotion"},
    }
    columns = {}
    for sheet, row in worksheet(path):
        if sheet not in columns:
            matches = [
                (name, k)
                for k, v in row.items()
                for name, choices in fields.items()
                if normalize(v) in choices
            ]
            found = dict(matches)
            if (
                len(matches) != len(fields)
                or set(found) != set(fields)
                or len(set(found.values())) != len(fields)
            ):
                raise ValueError("Unrecognized listener header " + repr(row)[:320])
            columns[sheet] = found
            continue
        raw = {name: row[key] for name, key in columns[sheet].items()}
        filename = raw["file"]
        parsed = data.parse(filename if filename.lower().endswith(".wav") else filename + ".wav")
        if SPEC["emotions"][parsed.emotion] != data.canonical_emotion(normalize(raw["intended"])):
            raise ValueError("Intended label disagrees with filename")
        gender = {"m": "M", "f": "F", "male": "M", "female": "F"}[normalize(raw["sex"])]
        label = SPEC["emotions"].index(data.canonical_emotion(normalize(raw["heard"])))
        yield parsed, raw["rater"], gender, label


def pair_grid(keys, p):
    if p.shape != (len(keys), 7) or not np.allclose(p.sum(1), 1) or p.min() < 0 or len(keys) == 0:
        raise ValueError("Expected seven normalized vote counts per recording")
    blocks = defaultdict(list)
    for i, key in enumerate(keys):
        blocks[(key.actor, key.sentence, key.repetition)].append(i)
    unique = p.max(1) > 0.5
    plurality = p.argmax(1)
    pairs = []
    for ids in blocks.values():
        if sorted(keys[i].emotion for i in ids) != list(range(7)):
            raise ValueError("Missing or repeated delivery")
        for i, j in combinations(ids, 2):
            if unique[i] and unique[j] and plurality[i] != plurality[j]:
                pairs.append((i, j, plurality[i], plurality[j]))
    return np.array(pairs, dtype=int).reshape(-1, 4)


def population():
    inference.verified()
    names, _ = data.manifest()
    keys = [data.parse(name) for name in names]
    rows = list(records(LABELS))
    p = match(keys, rows)
    raters = Counter(row[1] for row in rows)
    if len(raters) != 50 or set(raters.values()) != {280}:
        raise ValueError("Expected 50 evaluators with 280 decisions each")
    design = pair_grid(keys, p)
    if not len(design):
        raise ValueError("No valid pair comparisons")
    intended = np.asarray([k.emotion for k in keys])
    summary = {
        "predictions": digest(data.ARCHIVE_LOCK),
        "labels": digest(LABELS),
        "label_source": SOURCE,
        "parser": digest(Path(__file__)),
        "recordings": len(keys),
        "people": len(raters),
        "ratings": len(rows),
        "majority": int((p.max(1) > 0.5).sum()),
        "agreement": float(p[np.arange(len(keys)), intended].mean()),
        "neutral": int((intended == 4).sum()),
        "cells": len(keys) // 7,
        "eligible_pairs": len(design),
        "possible_pairs": len(keys) * 3,
        "distribution": (2 * (np.eye(7)[intended].T @ p)).astype(int).tolist(),
    }
    return keys, p, design, summary


def measure(keys, votes, pairs, prediction):
    intended = np.array([k.emotion for k in keys])
    actor = prediction["actor"]
    scores = prediction["listener"]
    result = affect.measure(actor, scores, votes, intended, votes.max(1) > 0.5)
    chosen = scores.argmax(1)
    heads = votes == votes.max(1, keepdims=True)
    result["plurality"] = heads[np.arange(len(keys)), chosen] / heads.sum(1)
    result["neutral_false_alarm"] = np.where(intended == 4, chosen != 4, np.nan)
    i, j, y, z = pairs.T
    lp = log_softmax(scores, axis=1)
    margin = (lp[i, y] - lp[i, z]) + (lp[j, z] - lp[j, y])
    result["listener_pair_direction"] = (margin > 0).astype(float)
    result["listener_pair_both"] = ((chosen[i] == y) & (chosen[j] == z)).astype(float)
    return result


class Crossed:
    def __init__(self, actors, lines, rng, repeats):
        self.single = reference.Resample(actors, rng, repeats)
        labels, codes = np.unique(lines, return_inverse=True)
        n = len(labels)
        other = rng.multinomial(n, np.full(n, 1 / n), size=repeats)
        self.index = self.single.codes * n + codes
        self.weights = (self.single.draws[:, :, None] * other[:, None, :]).reshape(repeats, -1)

    def difference(self, values):
        delta, draws = self.single.draw(values)
        result = reference.difference(delta, draws)
        keep = np.isfinite(values)
        width = self.weights.shape[1]
        sums = np.bincount(self.index, weights=np.where(keep, values, 0), minlength=width)
        counts = np.bincount(self.index, weights=keep, minlength=width)
        total = self.weights @ counts
        crossed = np.divide(
            self.weights @ sums, total, out=np.full_like(total, np.nan), where=total > 0
        )
        result["crossed"] = reference.difference(delta, crossed)
        result["n"] = int(keep.sum())
        split = self.single.codes
        n = self.single.draws.shape[1]
        by_person = np.bincount(split, weights=np.where(keep, values, 0), minlength=n)
        denom = np.bincount(split, weights=keep, minlength=n)
        result["actors"] = {
            "lower": int((by_person < 0).sum()),
            "higher": int((by_person > 0).sum()),
            "eligible": int((denom > 0).sum()),
        }
        return result


def summary(scores):
    return {metric: float(np.nanmean(x)) for metric, x in scores.items()}


def screen(primary, full):
    bounds = SPEC["gate"]
    ce = primary["listener_ce"]
    return {
        "primary_gain": ce["delta"] <= bounds["primary_ce_max"],
        "upper_ci": ce["ci"][1] < bounds["upper_ci"],
        "full_depth_ce": full["listener_ce"]["ci"][1] <= bounds["full_depth_noninferiority_upper"],
        "full_depth_majority": full["majority_accuracy"]["delta"] >= bounds["majority_floor"],
    }


def score():
    locked = committed(AUDIT)
    keys, p, pairs, check = population()
    if check != locked:
        raise ValueError("Changed labels, outcomes or scoring code")
    actors = np.array([k.actor for k in keys])
    sentences = np.array([k.sentence for k in keys])
    rng = np.random.default_rng
    single = Crossed(actors, sentences, rng(SPEC["rng"]), SPEC["draws"])
    anchors = pairs[:, 0]
    paired = Crossed(actors[anchors], sentences[anchors], rng(SPEC["rng"]), SPEC["draws"])
    groups = defaultdict(list)
    runs = {}
    for name, sha in committed(data.ARCHIVE_LOCK)["models"].items():
        path = inference.BANK / (name + ".npz")
        if digest(path) != sha:
            raise ValueError("Prediction file changed after freeze")
        with np.load(path, allow_pickle=False) as file:
            values = measure(keys, p, pairs, file)
        runs[name] = summary(values)
        groups[name.rsplit(".", 1)[0]].append(values)
    controls = [*inference.CONTROLS, inference.PRIOR.BASE]
    plan = inference.exits.run.SPEC
    means = {}
    for name, sets in groups.items():
        if len(sets) != (1 if name in controls else len(plan["seed_order"])):
            raise ValueError("Incomplete seed panel")
        means[name] = reference.average(sets)
    main, baseline = SPEC["main"]
    full = SPEC["gate"]["minimum_majority_reference"]
    comparisons = [*plan["analysis"]["compare"], *[[main, k] for k in controls]]
    effects = {}
    for a, b in comparisons:
        effect = {}
        for metric, x in means[a].items():
            y = means[b][metric]
            if not np.array_equal(np.isnan(x), np.isnan(y)):
                raise ValueError("Paired populations differ")
            resample = paired if metric.startswith("listener_pair_") else single
            effect[metric] = resample.difference(x - y)
        effects[f"{a}-{b}"] = effect
    gates = screen(effects[f"{main}-{baseline}"], effects[f"{main}-{full}"])
    return {
        "audit": digest(AUDIT),
        "panel": locked,
        "primary": [main, baseline],
        "seed_order": plan["seed_order"],
        "runs": runs,
        "means": {k: summary(v) for k, v in means.items()},
        "effects": effects,
        "screen": gates,
        "passed": all(gates.values()),
        "reader": digest(Path(affect.__file__)),
        "statistics": digest(Path(reference.__file__)),
        "scope": "zero_shot_cross_corpus_no_local_training_two_listeners_per_recording",
        "promotion": False,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["pull", "audit", "score"])
    args = cli.parse_args()
    if args.stage == "pull":
        download()
    elif args.stage == "audit":
        _, _, _, record = population()
        write_once(AUDIT, record)
        print(json.dumps(record))
    else:
        result = score()
        write_once(RESULT, result)
        print(result["screen"], result["means"][SPEC["main"][0]])
