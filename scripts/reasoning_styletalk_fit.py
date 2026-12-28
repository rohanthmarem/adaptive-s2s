from __future__ import annotations

import csv
import io
import json
import platform
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy

from scripts.reasoning_direct_store import ROOT, digest, file_hash, read, require, save, sha
from scripts.reasoning_styletalk import canonical
from scripts.reasoning_styletalk_audio import key_for
from scripts.reasoning_styletalk_cache import SHARED, layout, verify
from scripts.reasoning_styletalk_model import (
    AXES, BLOCKS, EPS, MIX, NAMES, PRIORITY, REVERSE, SOLVER, Choice, Predictor, Words, compare, fit_model, oracle,
)
from scripts.reasoning_styletalk_pilot import SEAL
from scripts.reasoning_styletalk_release import (
    PLAN as RELEASE, ancestry, examine, git_blob, parse_rows, plan, training_bytes,
)

PLAN = RELEASE.with_name("fit_plan.json")
CACHE = RELEASE.with_name("cache.json")


@dataclass(frozen=True)
class Item:
    key: str
    group: str
    root: str
    fold: int
    words: Words
    reply: str
    labels: tuple


@dataclass(frozen=True)
class Challenge:
    key: str
    group: str
    words: Words
    options: tuple


@dataclass
class Cohort:
    items: list
    ledger: list
    counts: dict


def fold_index(root):
    return int(sha(b"styletalk_v1\0" + root.encode()), 16) % 5


def text_hash(text):
    return sha(canonical(text).encode())


def query_order(item):
    return sha(b"styletalk_query_v1\0" + item.key.encode())


def train_labels(payload):
    labels = {}
    for row in csv.DictReader(io.StringIO(payload.decode("utf-8-sig"), newline=""), strict=True):
        key = key_for(row["curr_audio_id"])
        require(key not in labels, "duplicate_question")
        tag = tuple(row["curr_" + name] for name in NAMES)
        require(all(x in axis for x, axis in zip(tag, AXES, strict=True)), "unknown_style")
        labels[key] = tuple(axis.index(x) for x, axis in zip(tag, AXES, strict=True))
    return labels


def bind(payload, manifest, keys):
    groups, _ = parse_rows(payload)
    roots, _, direct = examine(groups)
    labels = train_labels(payload)
    require(set(manifest) == labels.keys(), "manifest_keys")
    usable, repeated, short = layout(manifest)
    require(len(keys) == len(usable) and set(keys) == set(usable), "cache_keys")
    missing = {k: "repeated_pcm" for k in repeated} | {k: "short" for k in short}
    blocked = defaultdict(set)
    fold_by_ancestor = {}
    for group, rows in groups.items():
        root = roots[group]
        for marker in ancestry(rows):
            require(fold_by_ancestor.setdefault(marker, root) == root, "crossing_ancestor")
        for row in rows:
            k = key_for(row.question_path)
            require(k in labels, "question_key")
            if k in missing:
                direct[group].add(missing[k])
        blocked[root].update(direct[group])
    items, ledger = [], []
    excluded, reasons = Counter(), Counter()
    for group, rows in sorted(groups.items()):
        root = roots[group]
        fold = fold_index(root)
        if blocked[root]:
            excluded[len(rows)] += 1
            reasons.update(blocked[root])
        for row in rows:
            key = key_for(row.question_path)
            ledger.append(dict(query=key, group=text_hash(group), component=text_hash(root), fold=fold,
                               direct=sorted(direct[group]), reasons=sorted(blocked[root]), arity=len(rows)))
            if not blocked[root]:
                items.append(Item(key, group, root, fold, Words(row.history, row.current), row.reply, labels[key]))
    require(len(ledger) == len(labels) == len({x["query"] for x in ledger}), "incomplete_ledger")
    require(len({manifest[item.key]["sha256"] for item in items}) == len(items), "replay")
    counts = dict(raw_rows=len(labels), retained_rows=len(items), excluded_rows=len(labels) - len(items),
                  repeated_rows=len(repeated), short_rows=len(short), components=len(set(roots.values())),
                  retained_components=len({item.root for item in items}), excluded_pairs=excluded[2],
                  excluded_singletons=excluded[1], direct_or_inherited_groups=dict(reasons),
                  group_sizes=dict(Counter(str(len(rows)) for rows in groups.values())))
    return Cohort(sorted(items, key=query_order), sorted(ledger, key=lambda x: x["query"]), counts)


def partitions(items):
    require(len(items) == len({item.key for item in items}), "duplicate_query")
    require(all(x.fold == fold_index(x.root) for x in items), "fold")
    for number in range(5):
        train = [x for x in items if x.fold != number]
        valid = [x for x in items if x.fold == number]
        require(train and valid and not ({x.root for x in train} & {x.root for x in valid}), "crossing_component")
        yield train, valid


def by_group(items):
    grouped = defaultdict(list)
    for item in items:
        grouped[item.group].append(item)
    for rows in grouped.values():
        require(len({x.words for x in rows}) == 1 and len(rows) in (1, 2, 3), "invalid_group")
        rows.sort(key=query_order)
    return grouped


def challenges(items):
    grouped = by_group(items)
    options = {k: tuple(sorted([x.reply for x in rows], key=text_hash)) for k, rows in grouped.items()}
    return [Challenge(x.key, x.group, x.words, options[x.group]) for x in sorted(items, key=query_order)]


def circular(items):
    grouped = by_group(items)
    require(len(grouped) > 1, "rotation_groups")

    def order(group):
        words = grouped[group][0].words
        return digest([words.history, words.current]), group

    indexed = {x.key: i for i, x in enumerate(items)}
    flat = [indexed[x.key] for group in sorted(grouped, key=order) for x in grouped[group]]
    shift = max(map(len, grouped.values()))
    donors = np.empty(len(items), dtype=int)
    donors[flat] = flat[shift:] + flat[:shift]
    require(np.array_equal(np.sort(donors), np.arange(len(items))), "rotation_permutation")
    require(all(items[j].group != item.group for item, j in zip(items, donors, strict=True)), "rotation_overlap")
    return donors


def choose(counts):
    return max(PRIORITY, key=counts.__getitem__)


def as_lists(vectors):
    return [v.tolist() for v in vectors]


def predict(model, requests, signals):
    require(all(type(x) is Challenge for x in requests), "unblinded_input")
    require(len({x.key for x in requests}) == len(requests), "repeated_query")
    require({x.key for x in requests} == set(signals), "signal_join")
    groups = by_group(requests)
    donors = circular(requests)
    siblings = {}
    for rows in groups.values():
        require(all(len(x.options) == len(rows) and x.options == rows[0].options for x in rows), "candidate_set")
        require(len({text_hash(k) for k in rows[0].options}) == len(rows), "duplicate_candidate")
        for j, request in enumerate(rows):
            siblings[request.key] = (rows[0].key, rows[(j + 1) % len(rows)].key)
    heard = {x.key: model.listen(x.words, signals[x.key]) for x in requests}
    predictions = []
    for x, donor in zip(requests, donors, strict=True):
        keys = [text_hash(text) for text in x.options]
        choices = [model.candidate(x.words, text) for text in x.options]
        h = heard[x.key]
        record = dict(query=x.key, candidates=keys, prior=as_lists(h.prior), orders=0,
                      audio={k: as_lists(v) for k, v in h.audio.items()},
                      replies=[as_lists(c.posterior) for c in choices])
        if len(choices) > 1:
            independent, winners, _ = compare(h, choices)
            fixed, shifted = siblings[x.key]
            cross = model.listen(x.words, signals[requests[donor].key]).audio["small"]
            controls = dict(fixed_input=heard[fixed].audio["small"],
                            reversed_audio_in_context=heard[shifted].audio["small"], circular_audio=cross)
            scores, picks, orders = compare(h, choices, controls)
            require(all(scores[k] == independent[k] and picks[k] == winners[k] for k in independent),
                    "sibling_interference")
            record.update(orders=orders, scores=scores, rotation=(
                fixed, shifted, requests[donor].key
            ), picks={k: keys[j] if j is not None else None for k, j in picks.items()})
        predictions.append(record)
    return predictions


def restore(vectors):
    return tuple(np.asarray(v) for v in vectors)


def validate_choices(record, keys):
    signals = (*BLOCKS, "circular_train_labels", "small_wide_mean", "reversed_style", "uniform",
               "fixed_input", "reversed_audio_in_context", "circular_audio")
    expected = {"missing", "lexical_only", "reply_only", "prior_only"}
    for signal in signals:
        for mode in ("soft", "hard"):
            arm = f"{signal}_{mode}"
            expected.add(arm)
            expected.update(f"{arm}_{axis}" for axis in NAMES)
    require(set(record["scores"]) == set(record["picks"]) == expected, "arm_set")
    for arm, scores in record["scores"].items():
        require(len(scores) == 2 and np.isfinite(scores).all(), "invalid_scores")
        delta = scores[0] - scores[1]
        correct = keys[0] if delta > EPS else keys[1] if delta < -EPS else None
        require(record["picks"][arm] == correct, "winner_mismatch")


def summarize(records, items, denominator):
    expected = {x.key: x for x in items}
    requests = {x.key: x for x in challenges(items)}
    require(len(expected) == len(items), "nonunique_items")
    seen, orders = set(), 0
    both = {}
    covered, correct = Counter(), Counter()
    styles = defaultdict(Counter)
    for record in records:
        key = record["query"]
        require(key in expected and key not in seen, "duplicate_prediction")
        seen.add(key)
        item, request = expected[key], requests[key]
        keys = [text_hash(x) for x in request.options]
        require(keys == record["candidates"], "unmatched_options")
        gold = text_hash(item.reply)
        audio = record["audio"]
        styles_by_model = audio | {
            "text_prior": record["prior"],
            "text_gold_diagnostic": record["replies"][keys.index(gold)],
            "small_wide_mean": [.5 * (np.asarray(a) + b) for a, b in zip(audio["small"], audio["wide"], strict=True)],
        }
        for name, values in styles_by_model.items():
            for axis, target, probs in zip(NAMES, item.labels, values, strict=True):
                styles[name][axis] += int(np.argmax(probs) == target)
        if len(keys) == 1:
            require(record["orders"] == 0, "singleton")
            continue
        require(len(keys) == 2 and record["orders"] == 2, "training_orders")
        validate_choices(record, keys)
        orders += record["orders"]
        choices = [Choice(restore(v), 0, 0) for v in record["replies"]]
        idx = oracle(restore(record["prior"]), choices, item.labels)
        picks = record["picks"] | {"postlock_oracle": None if idx is None else keys[idx]}
        group = both.setdefault(item.group, Counter())
        require(not group or set(picks) == set(group), "mismatched_arms")
        for name, response in picks.items():
            require(response is None or response in keys, "foreign_response")
            success = int(response == gold)
            covered[name] += int(response is not None)
            correct[name] += success
            group[name] += success
    require(seen == expected.keys() and 0 < len(both) <= denominator, "incomplete_join")
    require(orders == 4 * len(both), "incomplete_pairs")
    complete = {k: sum(int(group[k] == 2) for group in both.values()) for k in covered}
    require(all(n == 0 for k, n in complete.items() if k.startswith((
        "prior_only", "missing", "fixed_input_", "uniform_", "lexical_only", "reply_only"
    ))), "constant_won")
    require(not covered["missing"] and not covered["prior_only"], "prior_won")
    return dict(pairs=denominator, scored_pairs=len(both), orders=orders, complete=complete,
                order_effects=0, prior_ties=2 * len(both) - covered["prior_only"],
                unavailable={"voice_only": "no authenticated TTS identity"},
                turns=2 * denominator, covered_turns=dict(covered), correct_turns=dict(correct),
                style_rows=len(items), style_correct={k: dict(v) for k, v in styles.items()},
                selected=choose(complete))


def validate_plan(config):
    settings, population = config["model"], config["population"]
    require(settings["classes"] == [list(x) for x in AXES], "class_order")
    require(settings["tie_abs"] == EPS and settings["smoothing"] == MIX, "estimator")
    require(settings["solver"] == dict(method="L-BFGS-B", **SOLVER, success_required=True), "solver")
    require(config["controls"]["reverse"] == [list(x) for x in REVERSE], "reverse_map")
    require(population["folds"] == 5 and population["priority"] == list(PRIORITY), "selection")
    require(set(settings["features"]) == set(BLOCKS), "blocks")


def source_pins(config):
    pins = config["inherits"]
    require(git_blob(RELEASE.read_bytes()) == pins["release_blob"], "release_changed")
    release = plan(file_hash(RELEASE))
    require(file_hash(RELEASE.with_name("design.json")) == pins["design"], "design")
    verify(pins["cache_plan"])
    require(file_hash(CACHE) == pins["cache_receipt"], "cache_receipt")
    cache = read(CACHE)
    require(cache["guard"]["ok"] and cache["matched"] and cache["guard"]["pin"] == pins["cache_plan"], "guard")
    for name, arm in cache["arms"].items():
        require(arm["passes"] and digest(arm) == cache["guard"]["tasks"][name]["sha256"], "changed_arm")
    return release, cache


def private_file(path, root, expected):
    require(path.resolve() == path and path.is_file() and path.is_relative_to(root), "private_path")
    require(file_hash(path) == expected, "private_digest")


def load_features(name, cache, keys, manifest):
    folder = ROOT / cache["work"]
    summary = cache["arms"][name]
    path = folder / (name + ".npz")
    private_file(path, ROOT / "out/reasoning/styletalk/train_cache", summary["cache"]["sha256"])
    require(path.stat().st_size == summary["cache"]["bytes"] <= 16 * 2**20, "cache_size")
    require(digest(keys) == summary["ordered_keys"] and len(keys) == summary["count"], "ordering")
    with np.load(path, allow_pickle=False) as values:
        require(set(values.files) == {*SHARED, "pooled"}, "cache_fields")
        arrays = {k: values[k] for k in values.files}
    require(np.array_equal(arrays["keys"], np.asarray(keys, dtype="S64")), "changed_keys")
    ticks, tails = np.divmod(np.array([manifest[k]["frames"] for k in keys]), 1280)
    require(np.array_equal(ticks, arrays["ticks"]) and np.array_equal(tails, arrays["tails"]), "geometry")
    require(np.array_equal(ticks[:, None], arrays["timing"]), "timing")
    require(ticks.sum() == summary["ticks"] and tails.sum() == summary["tail_samples"], "totals")
    return arrays


def load_inputs(config):
    validate_plan(config)
    release, cache = source_pins(config)
    seal = read(SEAL)
    path = ROOT / seal["attempt"] / "current/manifest.json"
    private_file(path, ROOT / "out/reasoning/styletalk/train_audio", seal["inventory"]["collection"])
    manifest = read(path)
    keys, repeated, short = layout(manifest)
    pop = config["population"]
    require(len(keys) == pop["cached"] and len(repeated) == pop["repeated_rows"] and not short, "population")
    require(cache["arms"]["small"]["ticks"] == pop["ticks"], "tick_count")
    small, wide = [load_features(k, cache, keys, manifest) for k in ("small", "wide")]
    require(all(np.array_equal(small[k], wide[k]) for k in SHARED), "unmatched_caches")
    require(cache["arms"]["small"]["input_frames"] == cache["arms"]["wide"]["input_frames"], "frames")
    blocks = {k: small[k] for k in ("timing", "static32", "pitch_level_clock", "causal42")}
    blocks.update(explicit_contour=small["contour"], small=small["pooled"], wide=wide["pooled"])
    for k, width in config["model"]["features"].items():
        require(blocks[k].shape == (len(keys), width) and np.isfinite(blocks[k]).all(), "feature_shape")
    cohort = bind(training_bytes(release), manifest, keys)
    require(cohort.counts["raw_rows"] == pop["release"], "train_size")
    require(cohort.counts["group_sizes"] == {"1": pop["singletons"], "2": pop["pairs"]}, "arity")
    approved = {item.key for item in cohort.items}
    signals = {k: {field: arr[j] for field, arr in blocks.items()} for j, k in enumerate(keys) if k in approved}
    require(len(signals) == len(approved), "incomplete_signals")
    return cohort, signals


def train(items, signals):
    require(len(items) == len(signals) and set(signals) == {x.key for x in items}, "training_boundary")
    donors = circular(items)
    data = {name: np.stack([signals[x.key][name] for x in items]) for name in BLOCKS}
    model = fit_model([x.words for x in items], [x.reply for x in items], data,
                      np.array([x.labels for x in items]), donors)
    return model, dict(queries=len(items), components=len({x.root for x in items}),
                       training_keys=digest([x.key for x in items]),
                       rotated_keys=digest([items[k].key for k in donors]), iterations=model.iterations,
                       widths=[len(model.text.vocab), len(model.reply.vocab)], model=model.fingerprint())


def write_rows(path, records):
    with path.open("xb") as handle:
        for row in records:
            line = json.dumps(row, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
            handle.write(line.encode() + b"\n")
    return file_hash(path)


def predictions(folder, folds):
    for fold in folds:
        path = folder / fold["file"]
        require(file_hash(path) == fold["sha256"], "prediction_digest")
        with path.open("rb") as handle:
            for line in handle:
                yield json.loads(line)


def cross_validate(folder, cohort, signals):
    locks = []
    for number, (training, valid) in enumerate(partitions(cohort.items)):
        started = time.monotonic()
        model, proof = train(training, {t.key: signals[t.key] for t in training})
        fitted = time.monotonic()
        records = predict(model, challenges(valid), {v.key: signals[v.key] for v in valid})
        name = f"fold_{number}.jsonl"
        pin = write_rows(folder / name, records)
        locks.append(dict(fold=number, file=name, sha256=pin, validation_rows=len(valid), fit=proof,
                          validation_keys=digest([x.key for x in valid]),
                          validation_components=len({x.root for x in valid}),
                          fit_seconds=fitted - started, predict_and_save_seconds=time.monotonic() - fitted))
        del records, model
    return locks


def software():
    from importlib.metadata import distribution

    hashes = {name: sha(distribution(name).read_text("RECORD").encode()) for name in ("numpy", "scipy")}
    return dict(python=sys.version, executable=file_hash(Path(sys.executable)), platform=platform.machine(),
                numpy=np.__version__, scipy=scipy.__version__, distribution_record_sha256=hashes)


def replay(model, items, signals):
    rows = []
    for item in items:
        result = model.listen(item.words, signals[item.key])
        choice = model.candidate(item.words, item.reply)
        rows.append(dict(prior=as_lists(result.prior), q={k: as_lists(v) for k, v in result.audio.items()},
                         t=as_lists(choice.posterior), lexical=choice.lexical, unigram=choice.unigram))
    return digest(rows)


def run_fit(config, folder):
    cohort, signals = load_inputs(config)
    save(folder / "partition.json", cohort.ledger)
    folds = cross_validate(folder, cohort, signals)
    lock = dict(folds=folds, partition=file_hash(folder / "partition.json"), software=software())
    save(folder / "oof_lock.json", lock)
    require(file_hash(folder / "oof_lock.json") == digest(lock), "unsealed_oof")
    metrics = summarize(predictions(folder, folds), cohort.items, config["population"]["pairs"])
    require(cohort.counts["excluded_pairs"] + metrics["scored_pairs"] == metrics["pairs"], "lost_pairs")
    save(folder / "comparison.json", metrics)
    source_pins(config)
    started = time.monotonic()
    model, proof = train(cohort.items, signals)
    destination = folder / "final"
    pins = model.write(destination)
    selected = [next(x for x in cohort.items if x.fold == fold) for fold in range(5)]
    check = replay(model, selected, signals)
    del model
    loaded = Predictor.load(destination, pins)
    require(loaded.fingerprint() == proof["model"] and replay(loaded, selected, signals) == check, "model_reload")
    final = dict(proof=proof, pins=pins, seconds=time.monotonic() - started, replay=check,
                 selected=metrics["selected"], primary="small_soft", training_only=True,
                 oof_lock=digest(lock), comparison=digest(metrics), registration=file_hash(PLAN))
    save(folder / "predictor.json", final)
    require(file_hash(folder / "comparison.json") == digest(metrics), "changed_comparison")
    require(file_hash(folder / "predictor.json") == digest(final), "changed_predictor")
    return dict(training_only=True, cohort=cohort.counts, oof=lock, final=final, metrics=metrics,
                predictor=digest(final), voice_identity="unavailable", held_access=False)
