from __future__ import annotations

import itertools
import math
import zipfile
from collections import Counter, defaultdict
from statistics import fmean

from scripts.adept_contrast import agreement, choices, evidence, localization, option_order
from scripts.adept_inventory import EXP, SOURCE, InputsOnly, fingerprint, index, normalize, readings
from scripts.adept_transfer import BASE, DATA, panel, vectors
from scripts.reasoning_direct_store import digest, file_hash, parse, read, require, save

CONDITIONS = ("primary", "equal", "heard")
TOPICS = ("syntax", "tonicity")
COMMON = ("learned", "explicit", "explicit_matched", "timing", "duration", "shifted", "position", "constant")
SIDE = ("text", "first")


def arms(topic):
    return COMMON + (("gap", "shift_focus") if topic == "syntax" else ())


def bank(rows, families, prompts):
    groups = defaultdict(list)
    for r in rows:
        groups[r.topic, r.actor, fingerprint(r.text)].append(r)
    options, answers, proof = {}, [], []
    for (topic, actor, script), pair in groups.items():
        require(len(pair) == 2 and pair[0].label != pair[1].label, "pair_integrity")
        raw = []
        for r in pair:
            family = families[topic, r.label, r.stem]
            table = prompts[family][r.stem]
            require(isinstance(table, dict), "prompt_structure")
            raw.append(table.get(r.label))
        require(all(isinstance(t, str) or t is None for t in raw), "choice_type")
        order = option_order(raw) if all(raw) else None
        keys = [r.wave.key for r in pair]
        if order:
            keys.sort(key=lambda k: order.index(normalize(raw[[r.wave.key for r in pair].index(k)])))
        else:
            keys.sort()
        for key in keys:
            options[key] = order
        proof.append((script, actor, topic, sorted(keys)))
        answers.append(dict(script=script, actor=actor, topic=topic, keys=keys, valid=bool(order)))
    require(len(options) == 2 * len(answers), "duplicate_key")
    return options, answers, digest(sorted(proof))


def extract():
    keys = {r["key"]: r for r in panel()}
    vectors()
    with InputsOnly(SOURCE) as data:
        entries = index(data)
        rows = [r for r in readings(data, 5) if r.wave.key in keys]
    require({r.wave.key: r.wave.blind(r.text) for r in rows} == keys, "input_drift")
    families = {(topic, label, stem): f for topic, f, label, stem in entries}
    with zipfile.ZipFile(SOURCE) as z:
        names = [f for f in z.infolist() if f.filename.split("/")[-1] == "adept_prompts.json"
                 and "__MACOSX" not in f.filename]
        require(len(names) == 1 and names[0].file_size <= 4 * 2**20, "prompt_member")
        prompts = parse(z.read(names[0]).decode("utf-8-sig"))
    options, answers, proof = bank(rows, families, prompts)
    require(DATA["cohort"]["pair_set"] == proof and set(options) == set(keys), "pair_hash")
    save(BASE / "catalog.json", options)
    save(BASE / "sealed/targets.json", answers)
    save(BASE / "catalog_lock.json", dict(bank=digest(options), targets=digest(answers), proof=proof))


def predict(record, pair):
    output = {}
    for c, item in record["conditions"].items():
        words, views = item["words"], item["views"]
        output[c] = {}
        for topic in TOPICS:
            votes = {a: [None, None] for a in arms(topic) + SIDE}
            mask = []
            if pair:
                mask = list(evidence(words, pair, topic))
                for j, order in enumerate((pair, pair[::-1])):
                    result = choices(words, order, views)
                    for a in votes:
                        votes[a][j] = result[a] if a in SIDE else result.get(topic, {}).get(a)
                for name, (x, y) in votes.items():
                    if name != "first":
                        require((x is None and y is None) or (x in (0, 1) and y == 1 - x), "order_bias")
            output[c][topic] = {"votes": votes, "mask": mask}
    return output


def decide():
    source = vectors()
    catalog = read(BASE / "catalog.json")
    lock = read(BASE / "catalog_lock.json")
    require(set(source) == set(catalog) and digest(catalog) == lock["bank"], "catalog_drift")
    predicted = {key: predict(item, catalog[key]) for key, item in source.items()}
    save(BASE / "predictions.json", predicted)
    save(EXP / "decisions.json", {
        "vectors": file_hash(EXP / "vectors.json"), "catalog": lock, "n": len(predicted),
        "decisions": digest(predicted),
        "conditions": {c: digest({k: v[c] for k, v in predicted.items()}) for c in CONDITIONS},
    })


def edits(a, b):
    last = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(row[-1] + 1, last[j] + 1, last[j - 1] + (x != y)))
        last = row
    return last[-1]


def analyze(pair, source, predictions, c):
    topic = pair["topic"]
    items = [source[k]["conditions"][c] for k in pair["keys"]]
    readouts = [predictions[k][c][topic] for k in pair["keys"]]
    aligned = all(t["views"] for t in items)
    same = items[0]["words"] == items[1]["words"]
    require(same or c == "heard", "script_drift")
    mask = readouts[0]["mask"]
    if same:
        require(mask == readouts[1]["mask"], "mask_drift")
    results = {}
    for name in arms(topic) + SIDE:
        votes = [r["votes"][name] for r in readouts]
        good = [[0, 1], [1, 0]]
        hits = sum(x == y for x, y in zip(votes, good))
        wrong = sum(x == y for x, y in zip(votes, good[::-1]))
        require(int(votes[::-1] == good) == int(wrong == 2), "swap")
        require(all([x, x] != good for x in votes), "duplicate")
        if same and name in SIDE + ("position", "constant"):
            require(hits != 2, "static_pair")
        loc = None
        if name not in SIDE and same and aligned and mask:
            a, b = (t["views"][topic][name] for t in items)
            loc = localization(mask, a, b)
            require(loc == localization(mask, b, a) and localization(mask, a, a) is None, "local_symmetry")
            seen = [(m, x, y) for m, x, y in zip(mask, a, b, strict=True) if None not in (x, y)]
            if loc is not None:
                m, left, right = zip(*seen)
                avg = fmean(localization(m[i:] + m[:i], left, right) for i in range(len(m)))
                require(abs(avg) < 1e-10, "rotation_null")
        results[name] = dict(hit=hits, wrong=wrong, strict=int(hits == 2), reversed=int(wrong == 2),
                             answered=sum(None not in v for v in votes),
                             inconsistent=sum(None not in v and v[0] == v[1] for v in votes),
                             loc=loc)
    return dict(pair=pair, scores=results, aligned=aligned, same=same, support=all(
        -1 in row["mask"] and 1 in row["mask"] for row in readouts
    ), any_mask=all(any(row["mask"]) for row in readouts))


def clusters(rows, value):
    by = defaultdict(list)
    for row in rows:
        by[row["pair"]["script"]].append(value(row))
    return [fmean(group) for group in by.values()]


def primary(rows):
    values = clusters(rows, lambda r: (r["scores"]["learned"]["loc"] or 0) -
                                     (r["scores"]["explicit"]["loc"] or 0))
    target = abs(sum(values))
    draws = [0.]
    for value in values:
        draws = [a + b for a in draws for b in (value, -value)]
    leave = [(sum(values) - v) / (len(values) - 1) for v in values] if len(values) > 1 else []
    return dict(delta=fmean(values), scripts=len(values), exact_p=sum(abs(t) >= target - 1e-12 for t in draws) /
                len(draws), leave_one_out=[min(leave), max(leave)] if leave else None)


def summarize(rows):
    if not rows:
        return {"pairs": 0}
    methods = {}
    for name in sorted(set.intersection(*(set(r["scores"]) for r in rows))):
        scores = [r["scores"][name] for r in rows]
        align = [s["loc"] for s in scores if s["loc"] is not None]
        counts = Counter()
        for s in scores:
            counts.update(both_correct=s["strict"], both_wrong=s["reversed"], one_correct=int(s["hit"] == 1),
                          correct=s["hit"], answered=s["answered"], order_disagreements=s["inconsistent"],
                          incomplete=int(s["answered"] < 2))
        wins = [r["scores"]["learned"]["strict"] - r["scores"][name]["strict"] for r in rows]
        methods[name] = dict(
            **counts, accuracy=counts["correct"] / (2 * len(rows)), coverage=counts["answered"] / (2 * len(rows)),
            conditional=counts["correct"] / counts["answered"] if counts["answered"] else None,
            learned_wins=wins.count(1), learned_losses=wins.count(-1),
            loc_covered=len(align), loc_conditional=fmean(align) if align else None,
            loc_script_mean=fmean(clusters(rows, lambda r: r["scores"][name]["loc"] or 0)),
            strict_script_mean=fmean(clusters(rows, lambda r: r["scores"][name]["strict"])),
        )
    return dict(pairs=len(rows), mask_both_sides=sum(r["support"] for r in rows),
                any_mask=sum(r["any_mask"] for r in rows), aligned=sum(r["aligned"] for r in rows), methods=methods)


def compare_actors(pairs, source, catalog, condition):
    groups = defaultdict(list)
    for p in pairs:
        groups[p["topic"], p["script"]].append(p)
    result = {}
    for topic in TOPICS:
        shared = [v for (t, _), v in groups.items() if t == topic and len(v) == 2]
        scores = defaultdict(list)
        for group in shared:
            keys = list(itertools.chain.from_iterable(p["keys"] for p in group))
            items = [source[k]["conditions"][condition] for k in keys]
            if not all(p["valid"] for p in group) or not all(catalog[k] == catalog[keys[0]] for k in keys):
                continue
            if not all(t["views"] and t["words"] == items[0]["words"] for t in items):
                continue
            for name in arms(topic):
                a, b, u, v = (t["views"][topic][name] for t in items)
                x = agreement(a, b, u, v)
                if x is not None:
                    require(math.isclose(x, -agreement(a, b, v, u), abs_tol=1e-10), "actor_flip")
                    scores[name].append(x)
        result[topic] = dict(shared=len(shared), arms={
            k: {"n": len(scores[k]), "mean": fmean(scores[k]) if scores[k] else None} for k in arms(topic)
        })
    return result


def evaluate(pairs, source, predictions, catalog):
    require(set(source) == set(predictions) == set(catalog) == {k for p in pairs for k in p["keys"]}, "key_join")
    require(len(source) == 2 * len(pairs), "duplicated_keys")
    total, errors = 0, 0
    for record in source.values():
        conditions = record["conditions"]
        a, b = conditions["primary"]["words"], conditions["heard"]["words"]
        total += len(a)
        errors += edits(a, b)
    output = {"pairs": len(pairs), "missing_options": sum(not p["valid"] for p in pairs),
              "word_errors": errors, "reference_words": total, "wer": errors / total}
    shared = Counter((p["topic"], p["script"]) for p in pairs)
    for c in CONDITIONS:
        rows = [analyze(p, source, predictions, c) for p in pairs]
        if c == "primary":
            output["localization"] = primary(rows)
        strata = {"all": rows, "aligned": [r for r in rows if r["aligned"]],
                  "both_sides": [r for r in rows if r["support"]],
                  "both_actors": [r for r in rows if shared[r["pair"]["topic"], r["pair"]["script"]] == 2]}
        if c == "heard":
            strata["identical_heard"] = [r for r in rows if r["same"]]
        for label in ("topic", "actor"):
            for key in sorted({p[label] for p in pairs}):
                strata[key] = [r for r in rows if r["pair"][label] == key]
        output[c] = {name: summarize(group) for name, group in strata.items()}
        output[c]["agreement"] = compare_actors(pairs, source, catalog, c)
    return output


def score():
    source = vectors()
    sealed = read(EXP / "decisions.json")
    predicted = read(BASE / "predictions.json")
    catalog = read(BASE / "catalog.json")
    require(file_hash(EXP / "vectors.json") == sealed["vectors"] and digest(predicted) == sealed["decisions"]
            and digest(catalog) == sealed["catalog"]["bank"], "prediction_lock")
    pairs = read(BASE / "sealed/targets.json")
    require(digest(pairs) == sealed["catalog"]["targets"] and len(pairs) == 17, "targets_changed")
    results = evaluate(pairs, source, predicted, catalog)
    results.update(decision_lock=file_hash(EXP / "decisions.json"), nominal_pairs=20, excluded_clips=6)
    save(BASE / "all_scores.json", results)
    public = {"full_aggregate_digest": digest(results)}
    for key, value in results.items():
        if key not in CONDITIONS:
            public[key] = value
            continue
        public[key] = {}
        for stratum, info in value.items():
            if stratum in ("all", "syntax", "tonicity", "agreement") or not info["pairs"]:
                public[key][stratum] = info
            else:
                public[key][stratum] = info | {"methods": {
                    name: {field: item[field] for field in ("both_correct", "both_wrong", "answered", "loc_script_mean")}
                    for name, item in info["methods"].items() if name in ("learned", "timing", "explicit")
                }}
    save(EXP / "score.json", public)
