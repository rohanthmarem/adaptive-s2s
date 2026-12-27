import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts import v6_humdial_data as d
from scripts import v6_humdial_predict as inference
from scripts import v6_prosem as ps

SPEC = inference.SPEC
BOOT = SPEC["resample"]
ARMS = (*inference.MODELS, *inference.GROWTH)


def index(label):
    key = label.strip().casefold()
    for lang in d.SOURCE["languages"]:
        if key in d.PLAN["labels"][lang]:
            return d.PLAN["labels"][lang].index(key)
    raise ValueError("Unrecognized emotion name")


def annotation(lang, row):
    (turn,) = row["turns"]
    path = f"no_concat/{lang}/" + turn["split_audio_file"]
    _, source, prefix = d.groups(path)
    prompt = turn["prompt_text"].strip().splitlines()
    if len(prompt) != 5:
        raise ValueError("Expected four options")
    options = []
    for letter, field in zip("ABCD", prompt[1:], strict=True):
        match = re.fullmatch(letter + r"\.\s*(.+)", field.strip())
        if not match:
            raise ValueError("Invalid choice order")
        options.append(index(match[1]))
    if len(set(options)) < 3:
        raise ValueError("Expected three or four distinct alternatives")
    gold = index(turn["emotion"])
    distractor = index(turn["text_emotion"])
    answer = turn["answer"].strip()
    if answer in list("ABCD"):
        choice = "ABCD".index(answer)
    elif answer in prompt[1:]:
        choice = prompt[1:].index(answer)
    else:
        choice = options.index(index(answer))
    if options[choice] != gold:
        raise ValueError("Gold emotion differs from answer option")
    return {
        "id": row["dialogue_id"],
        "file": path,
        "language": lang,
        "source": source,
        "prefix": prefix,
        "gold": gold,
        "position": choice,
        "distractor": distractor,
        "options": options,
        "conflict": gold != distractor,
    }


def labels():
    table = {}
    for lang in d.SOURCE["languages"]:
        path = d.ROOT / (lang + ".jsonl")
        expected = d.SOURCE["sha256"][lang][0]
        if not path.exists():
            body = d.fetch(d.DATA + f"no_concat/{lang}/task4.jsonl", 1_000_000)
            if hashlib.sha256(body).hexdigest() != expected:
                raise ValueError("Changed task data")
            with path.open("xb") as out:
                out.write(body)
        if ps.digest(path) != expected:
            raise ValueError("Changed assessment")
        rows = [annotation(lang, json.loads(line)) for line in path.read_bytes().splitlines()]
        if len(rows) != d.COUNT or len({r["id"] for r in rows}) != d.COUNT:
            raise ValueError("Unexpected dialogue identifiers")
        for r in rows:
            if r["file"] in table:
                raise ValueError("Duplicate task input")
            table[r["file"]] = r
    recordings = d.manifest()
    if set(table) != {p for p, _, _ in recordings}:
        raise ValueError("Inexact input join")
    return [table[p] for p, _, _ in recordings]


def rates(logits, rows):
    x = np.asarray(logits, np.float64)
    n = len(rows)
    if n == 0 or x.shape != (n, 7) or not np.isfinite(x).all():
        raise ValueError("Expected seven real scores per recording")
    gold = np.array([r["gold"] for r in rows])
    target = np.array([r["position"] for r in rows])
    options = np.array([r["options"] for r in rows])
    k = np.arange(n)
    y = np.take_along_axis(x, options, axis=1)
    choice = y.argmax(axis=1)
    picked = options[k, choice]
    first = np.stack(
        [np.all(options[:, :j] != options[:, j, None], axis=1) for j in range(4)], axis=1
    )
    distinct = np.where(first, y, -np.inf)
    without_neutral = np.where(options == 4, -np.inf, y)
    seven = x.argmax(axis=1)
    text = np.array([r["distractor"] for r in rows])
    return {
        "four": (choice == target).astype(float),
        "seven": (seven == gold).astype(float),
        "ce4": np.logaddexp.reduce(y, axis=1) - y[k, target],
        "ce7": np.logaddexp.reduce(x, axis=1) - x[k, gold],
        "ce_unique": np.logaddexp.reduce(distinct, axis=1) - y[k, target],
        "non_neutral": (without_neutral.argmax(axis=1) == target).astype(float),
        "text_error4": ((picked == text) & (gold != text)).astype(float),
        "text_error7": ((seven == text) & (gold != text)).astype(float),
    }


def strata(rows):
    by = defaultdict(list)
    for i, r in enumerate(rows):
        by[r["language"], r["source"]].append(i)
    return dict(sorted(by.items()))


def weights(rows, draws, clustered=True):
    rng = np.random.default_rng(BOOT["seed"])
    n = len(rows)
    result = np.zeros((draws, n), np.float64)
    same = []
    for indices in strata(rows).values():
        lookup = defaultdict(list)
        for i in indices:
            lookup[rows[i]["prefix"] if clustered else i].append(i)
        groups = list(lookup.values())
        membership = {i: j for j, g in enumerate(groups) for i in g}
        member = np.array([membership[i] for i in indices])
        counts = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=draws)
        multiplicity = counts[:, member]
        result[:, indices] = (
            multiplicity * (len(indices) / n) / multiplicity.sum(axis=1, keepdims=True)
        )
        same.extend(groups)
    if not np.allclose(result.sum(axis=1), 1.0):
        raise ValueError("Bootstrap weights changed panel size")
    return result, same


def paired(values, rows, draws=BOOT["n"], matrices=None):
    if values.ndim != 2 or values.shape[1] != len(rows) or not np.isfinite(values).all():
        raise ValueError("Unpaired estimates")
    delta = values.mean(axis=0)
    if matrices is None:
        matrices = (weights(rows, draws), weights(rows, draws, False))
    (clusters, blocks), (items, _) = matrices
    keep = [
        (delta.sum() - delta[group].sum()) / (len(rows) - len(group))
        for group in blocks
        if len(group) < len(rows)
    ]

    def interval(w):
        return np.quantile(w @ delta, BOOT["interval"]).tolist()

    return {
        "mean": float(delta.mean()),
        "interval": interval(clusters),
        "item_interval": interval(items),
        "seed_effects": values.mean(axis=1).tolist(),
        "minimum_leave_prefix_out": float(min(keep)) if keep else None,
        "maximum_leave_prefix_out": float(max(keep)) if keep else None,
        "clusters": len(blocks),
    }


def slices(rows):
    indices = {"all": list(range(len(rows)))}
    for i, row in enumerate(rows):
        lang = row["language"]
        source = row["source"]
        status = "conflict" if row["conflict"] else "agreement"
        for tag in (
            lang,
            source,
            status,
            lang + "." + status,
            lang + "." + source,
            source + "." + status,
        ):
            indices.setdefault(tag, []).append(i)
    return indices


def summarize(measures, rows, ids):
    pooled = {k: v[:, ids].mean(axis=0) for k, v in measures.items()}
    classes = np.array([rows[i]["gold"] for i in ids])
    per_class = {
        d.PLAN["labels"]["en"][g]: {
            "n": int((classes == g).sum()),
            **{metric: float(pooled[metric][classes == g].mean()) for metric in ("four", "seven")},
        }
        for g in np.unique(classes)
    }
    return {
        "n": len(ids),
        **{k: float(v.mean()) for k, v in pooled.items()},
        "seeds": {
            k: v[:, ids].mean(axis=1).tolist()
            for k, v in measures.items()
            if k in ("four", "seven")
        },
        "macro_recall": {
            k: float(np.mean([a[k] for a in per_class.values()])) for k in ("four", "seven")
        },
        "classes": per_class,
    }


def shortcut(options):
    counts = Counter(options)
    return next((i for i, label in enumerate(options) if counts[label] > 1), 0)


def audit(rows):
    positions = Counter(r["position"] for r in rows)
    gold = Counter(r["gold"] for r in rows)
    available = Counter(o for r in rows for o in r["options"])
    exact_sets = defaultdict(Counter)
    for r in rows:
        exact_sets[tuple(sorted(r["options"]))][r["gold"]] += 1
    baseline = []
    for r in rows:
        guess = max(r["options"], key=lambda i: gold[i])
        baseline.append(guess == r["gold"])
    return {
        "n": len(rows),
        "majority_position": max(positions.values()) / len(rows),
        "repeated": sum(len(set(r["options"])) < 4 for r in rows),
        "repeated_gold": sum(r["options"].count(r["gold"]) > 1 for r in rows),
        "first_duplicate_or_A_correct": sum(shortcut(r["options"]) == r["position"] for r in rows),
        "uniform_distinct_non_neutral": float(
            np.mean(
                [
                    float(r["gold"] != 4 and r["position"] == r["options"].index(r["gold"]))
                    / len(set(r["options"]) - {4})
                    for r in rows
                ]
            )
        ),
        "majority_available_label": float(np.mean(baseline)),
        "choices_appearances": [available[k] for k in range(7)],
        "positions": [positions[k] for k in range(4)],
        "targets": [gold[k] for k in range(7)],
        "option_sets": len(exact_sets),
        "resubstitution_option_set_ceiling": sum(max(c.values()) for c in exact_sets.values())
        / len(rows),
        "text_distractor_offered": sum(
            r["conflict"] and r["distractor"] in r["options"] for r in rows
        ),
        "conflicts": sum(r["conflict"] for r in rows),
    }


def permutations(rows, count=SPEC["shuffle"]["permutations"]):
    rng = np.random.default_rng(SPEC["shuffle"]["seed"])
    draws = np.tile(np.arange(len(rows)), (count, 1))
    for ids in strata(rows).values():
        draws[:, ids] = rng.permuted(draws[:, ids], axis=1)
    return draws


def shuffled(logits, rows, maps):
    options = np.array([r["options"] for r in rows])
    gold = np.array([r["gold"] for r in rows])
    target = np.array([r["position"] for r in rows])
    four = []
    seven = []
    for x in logits:
        y = x[maps[:, :, None], options]
        four.append((y.argmax(axis=2) == target).mean(axis=1))
        seven.append((x.argmax(axis=1)[maps] == gold).mean(axis=1))
    return {
        key: {
            "mean": float(np.mean(raw)),
            "interval": np.quantile(np.mean(raw, axis=0), BOOT["interval"]).tolist(),
        }
        for key, raw in (("four", four), ("seven", seven))
    }


def metrics(logits, rows):
    trials = [rates(x, rows) for x in logits]
    return {key: np.stack([t[key] for t in trials]) for key in trials[0]}


def effects(arms, rows, panels):
    result = {}
    for tag in ("all", "en", "zh", "conflict", "agreement"):
        if tag not in panels:
            continue
        keep = panels[tag]
        subset = [rows[i] for i in keep]
        w = (weights(subset, BOOT["n"]), weights(subset, BOOT["n"], False))
        table = {}
        for left, right in SPEC["contrasts"]:
            table[left + "-" + right] = {
                key: paired((arms[left][key] - arms[right][key])[:, keep], subset, matrices=w)
                for key in ("four", "seven", "ce4", "ce7")
            }
        result[tag] = table
    return result


def decision(effects):
    comparison = "mixed.grown-mixed.matched"
    entry = effects["all"][comparison]
    delta = entry["four"]
    gates = [
        delta["mean"] >= 0.05 - 1e-12,
        delta["interval"][0] > 0,
        entry["seven"]["mean"] >= 0,
        min(effects[lang][comparison]["four"]["mean"] for lang in d.SOURCE["languages"]) >= 0,
        min(delta["seed_effects"]) >= 0,
        delta["minimum_leave_prefix_out"] is not None and delta["minimum_leave_prefix_out"] >= 0,
    ]
    return dict(zip(SPEC["gate"], map(bool, gates), strict=True)) | {"pass": bool(all(gates))}


def report(data, rows):
    panels = slices(rows)
    out = {
        "plan": ps.committed(d.CONFIG),
        "predictions": ps.committed(d.PREDICTIONS),
        "scorer": ps.committed(Path("scripts/v6_humdial_score.py")),
        "audit": ps.committed(d.CONFIG.with_name("humdial_audit.json")),
        "choice_audit_in_sample": {k: audit([rows[i] for i in ids]) for k, ids in panels.items()},
        "shuffle_unchanged_expected": len(strata(rows)) / len(rows),
    }
    maps = permutations(rows)
    for i, key in enumerate(("actor", "listener")):
        trials = {name: np.stack([data[k][i] for k in inference.variants(name)]) for name in ARMS}
        table = {name: metrics(x, rows) for name, x in trials.items()}
        out[key] = {
            "summary": {
                name: {k: summarize(v, rows, ids) for k, ids in panels.items()}
                for name, v in table.items()
            },
            "shuffled": {name: shuffled(x, rows, maps) for name, x in trials.items()},
        }
        if key == "listener":
            out["contrasts"] = effects(table, rows, panels)
            out["criteria"] = decision(out["contrasts"])
    return out


if __name__ == "__main__":
    data = inference.sealed()
    rows = labels()
    result = report(data, rows)
    ps.write_json(d.SCORE, result)
    print(result["criteria"])
    for name, row in result["listener"]["summary"].items():
        print(name, row["all"]["four"], row["all"]["seven"])
