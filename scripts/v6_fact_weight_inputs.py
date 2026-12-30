import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from scripts import run_v6_fact_weight as job
from scripts import run_v6_prefix_reuse as base
from scripts import v6_fact_pointer_inputs as old
from scripts import v6_fact_weight as worker
from scripts import v6_free_reply_data as corpus
from scripts import v6_free_reply_inputs as p46
from scripts import v6_grounded_data as upstream
from scripts import v6_grounded_inputs as grounded
from scripts import v6_reversal_inputs as chat
from scripts import v6_step_pointer_inputs as step
from scripts.v6_prosem import committed


SOURCES = (
    job.HERE, Path("scripts/v6_fact_weight_inputs.py"),
    Path("scripts/v6_fact_weight.py"), Path("scripts/v6_fact_weight_report.py"),
)
require = worker.require


def protocol():
    require(committed(job.PLAN) == job.PROTOCOL, "D41 registration changed")
    spec = json.loads(job.PLAN.read_bytes())
    require(
        spec["study"] == "D41" and spec["base"]["sha256"] == base.BASE
        and spec["base"]["revision"] == base.MODEL["revision"]
        and spec["base"]["p43_readers"] == job.READERS
        and spec["decode"]["timeout_s"] == job.TIMEOUT
        and spec["training"]["identifier_weight"] == worker.ALPHA
        and tuple(spec["training"]["arms"]) == worker.ARMS
        and set(spec["isolation"]["allow_probe_fields"]) == worker.BLIND
        and set(spec["isolation"]["extra_fit_fields"]) == worker.LABELS,
        "D41 specification mismatch",
    )
    for name, pin in spec["pinned"].items():
        require(committed(Path(name)) == pin, f"Changed dependency {name}")
    return spec


def order(domain, value):
    return hashlib.sha256(f"D41/{domain}/{value}".encode()).digest()


def prompt_hash(prompt):
    return hashlib.sha256("\0".join(content for _, content in prompt).encode()).digest()


def split():
    topics = corpus._order("train", corpus.TRAIN_TOPICS)
    schedule = corpus._schedule("train/history", corpus.TRAIN_OPTIONS, len(topics))
    require(len(set(topics)) == len(topics) == 64, "P46 training topics changed")
    by_fold = [[] for _ in range(4)]
    for topic, option in zip(topics, schedule, strict=True):
        by_fold[corpus.TRAIN_OPTIONS.index(option)].append(topic)
    require(all(len(group) == 16 for group in by_fold), "Training openings out of balance")
    for group in by_fold:
        group.sort(key=lambda topic: order("topic", topic))
    held = tuple(group[rank] for rank in range(4) for group in by_fold)
    train = {topic: i for i, group in enumerate(by_fold) for topic in group[4:]}
    require(len(train) == 48 and not train.keys() & set(held), "D41 training topic leakage")
    return train, held


def identifiers():
    eligible = corpus._order("identifiers", range(100, 1000))[192:]
    ids = sorted((i for i in eligible if i >= 500), key=lambda i: order("id", i))[:32]
    require(len(set(ids)) == 32, "Fresh identifiers unavailable")
    return tuple(
        tuple(map(str, sorted(ids[2 * b:2 * b + 2], reverse=bool((b // 4 + b % 4) % 2))))
        for b in range(16)
    )


def refit():
    train, _ = split()
    styles = corpus._schedule("realization", range(len(corpus.DIRECT)), 64)
    rows, folds = [], []
    for trial in corpus._trials(False):
        if trial.topic not in train:
            continue
        fold = train[trial.topic]
        require(
            old.spans(trial.messages)[1] == corpus.TRAIN_OPTIONS[fold][0] + " " + trial.topic,
            "Training prompt changed opening or topic",
        )
        targets = corpus._targets(trial.key(), styles[trial.block])
        rows.append(corpus.Example(trial.messages, targets))
        folds.append(fold)
    require(Counter(folds) == {i: 192 for i in range(4)}, "Refit folds incomplete")
    return tuple(rows), np.asarray(folds, np.int64)


def probe(requests, *, annotate=None):
    _, held = split()
    require(
        len(set(requests)) == len(requests) == 16
        and not set(requests).intersection(corpus.TRAIN_REQUESTS)
        and not set(requests).intersection(upstream.REQUESTS)
        and all(x.endswith("?") and not re.search(r"[\d\n\[\]]", x) for x in requests),
        "Expected 16 distinct fresh conversational requests",
    )
    rows = []
    for block, (topic, pair, request) in enumerate(zip(held, identifiers(), requests, strict=True)):
        rank, fold = divmod(block, 4)
        opening, states = corpus.TRAIN_OPTIONS[fold]
        pattern, direct, ask = corpus.TRAIN_RULES[block % 8]
        latest = corpus.TRAIN_OVERRIDES[(rank + fold) % 4]
        polarity = (1, 0) if (rank + fold // 2) % 2 else (0, 1)
        control = (block // 2 + 3 * (block % 2)) % 8
        for state, reverse, cue, override in corpus._cells(control):
            saved = states[corpus.STATES.index(state)]
            rule = " ".join(pattern.format(corpus.CUES[i], (direct, ask)[i ^ reverse]) for i in polarity)
            history = f"{opening} {topic} {pair[0]} or {pair[1]}, {saved}. {rule}"
            tag = "" if cue is None else f"[Private delivery: {cue}]\n"
            suffix = "" if override is None else " " + latest[override]
            messages = (
                ("system", corpus.SYSTEM), ("user", history), ("assistant", "Okay."),
                ("user", tag + request + suffix),
            )
            label = None if annotate is None else annotate(
                messages, block, topic, pair, state, reverse, cue, override,
            )
            rows.append((messages, label))
    rows.sort(key=lambda row: prompt_hash(row[0]))
    prompts, labels = zip(*rows, strict=True)
    require(len(set(prompts)) == len(prompts) == 256, "Incomplete D41 probe")
    return prompts if annotate is None else (prompts, labels)


def coverage(topics, bank):
    phrases = [re.findall("[a-z]+", s.lower()) for s in bank]
    words = {word for phrase in phrases for word in phrase}
    pairs = {pair for phrase in phrases for pair in zip(phrase, phrase[1:])}
    return {
        "adjacent_verb_object": sum(tuple(topic.split()) in pairs for topic in topics),
        "verb": sum(topic.split()[0] in words for topic in topics),
        "object": sum(topic.split()[1] in words for topic in topics),
        "both_words_anywhere": sum(set(topic.split()) <= words for topic in topics),
    }


def isolation(examples, prompts, requests):
    train, held = split()
    original = tuple(row.messages for row in examples)
    left, right = old.groups(original, 48), old.groups(prompts, 16)
    expected = {
        pair: corpus.TRAIN_OPTIONS[i % 4][0] + " " + held[i] for i, pair in enumerate(identifiers())
    }
    require(
        len(original) == 768 and right == expected and not set(original).intersection(prompts)
        and set(left.values()) == {corpus.TRAIN_OPTIONS[i][0] + " " + topic for topic, i in train.items()}
        and not {k for pair in left for k in pair} & {k for pair in right for k in pair},
        "D41 held topics or identifiers entered training",
    )
    return {
        "prior_P46_training_topics": len(held), "probe_topics": len(right), "refit_topics": len(left),
        "refit_topic_overlap": 0, "refit_identifier_overlap": 0, "probe_id_minimum_bound": 500,
        "refit_words": coverage(held, train), "P43_words": coverage(held, upstream.TRAIN_TOPICS),
        "P43_same_request": len(set(requests) & set(upstream.REQUESTS)),
        "probe_order_sha": hashlib.sha256(b"".join(map(prompt_hash, prompts))).hexdigest(),
        "refit_order_sha": hashlib.sha256(b"".join(map(prompt_hash, original))).hexdigest(),
    }


def span_mask(text, number, encoded):
    offsets = np.asarray(encoded.offsets, dtype=np.int64)
    require(offsets.shape == (len(encoded.ids), 2), "Missing training target offsets")
    matches = list(re.finditer(r"\d+", text))
    if number is None:
        require(not matches, "Identifier in a neither target")
        return np.zeros(len(encoded.ids), bool)
    require(
        len(matches) == 1 and matches[0][0] == number and re.fullmatch("[1-9][0-9]{2}", number),
        "Missing or ambiguous training identifier",
    )
    start, end = matches[0].span()
    mask = (offsets[:, 0] < end) & (offsets[:, 1] > start)
    pieces = offsets[mask]
    require(
        mask.any() and pieces[0, 0] == start and pieces[-1, 1] == end
        and (pieces[:, 1] > pieces[:, 0]).all() and (pieces[1:, 0] == pieces[:-1, 1]).all()
        and (np.diff(np.flatnonzero(mask)) == 1).all(),
        "Training identifier overlaps a carrier or has a gap",
    )
    return mask


def training_fields(examples, folds, tokenizer):
    targets = p46.pack_targets([row.targets for row in examples], tokenizer)
    state = np.empty(len(examples), np.int64)
    identifier = np.zeros_like(targets, bool)
    for i, row in enumerate(examples):
        pair = old.spans(row.messages)[0]
        state[i] = old.reference(pair, row.targets)
        number = None if state[i] == 2 else pair[state[i]]
        for j, text in enumerate(row.targets):
            encoded = p46._encode(tokenizer, text)
            active = span_mask(text, number, encoded)
            identifier[i, j, :len(active)] = active
            if number is not None:
                pieces = targets[i, j, identifier[i, j]].tolist()
                require(tokenizer.decode(pieces, skip_special_tokens=False) == number, "ID decode changed")
    start = step.weak_labels(examples, state, folds)
    return {"targets": targets, "state": state, "identifier": identifier, "fold": folds, "start": start}


def pack(prompts, tokenizer, template, config):
    reader = tuple(map(p46.fallback, prompts))
    table = grounded.pack(reader, lambda text: p46._encode(tokenizer, text), p46.READER_WIDTH)
    table["clause"] = np.zeros_like(table["prior"])
    marker = "<|im_start|>user\n"
    for i, msg in enumerate(reader):
        text = p46._render(msg, template)
        encoded = p46._encode(tokenizer, text)
        pos = text.index(marker) + len(marker)
        _, _, left, right = old.spans(msg)
        require(text.startswith(msg[1][1], pos), "Changed selection in prior turn")
        table["clause"][i] = old.clause_mask(encoded.offsets, pos + left, pos + right, table["prior"][i])
    return table | step.fragments(prompts, table["ids"], tokenizer, template, config)


def design(spec):
    requests = spec["split"]["requests"]
    rows, folds = refit()
    held = probe(requests)
    overlap = isolation(rows, held, requests)
    return rows, folds, held, overlap


def signature(overlap):
    return {
        "study": "D41", "protocol": job.PROTOCOL, "sources": {str(p): committed(p) for p in SOURCES},
        "tokenizer": chat.assets()[0], "overlap": overlap,
    }


def check_path():
    require(
        job.ROOT.resolve() == job.ROOT.absolute() and job.INPUTS.resolve() == job.INPUTS.absolute()
        and all(not job.packet(name).is_symlink() for name in worker.ROWS),
        "Redirected D41 inputs",
    )


def inventory(name, table):
    return {
        "sha": base.sha(job.packet(name)), "rows": len(table["ids"]),
        "fields": sorted(table), "prefixes": int(len(np.unique(table["history"], axis=0))),
        "max_words": int((table["words"][:, :, 0] >= 0).sum(1).max()),
        "max_reader": int((table["ids"] >= 0).sum(1).max()),
        "target_tokens_per_epoch": int((table["targets"] >= 0).sum()) if name == "train" else 0,
        "id_tokens_per_epoch": int(table["identifier"].sum()) if name == "train" else 0,
    }


def prepare(build):
    check_path()
    spec = protocol()
    examples, folds, held, overlap = design(spec)
    proof = signature(overlap) | {"tables": {}}
    tokenizer, template = p46.encoder()
    if build:
        job.ROOT.mkdir(parents=True, exist_ok=True)
    for name, prompts in (("train", tuple(row.messages for row in examples)), ("probe", held)):
        table = pack(prompts, tokenizer, template, spec["training"])
        if name == "train":
            table.update(training_fields(examples, folds, tokenizer))
        worker.validate(table, name)
        path = job.packet(name)
        if build and not job.INPUTS.exists() and not path.exists():
            with path.open("xb") as handle:
                np.savez_compressed(handle, **table)
        with np.load(path, allow_pickle=False) as saved:
            require(sorted(saved.files) == sorted(table), "D41 packet fields changed")
            for key, value in table.items():
                array = saved[key]
                require(array.dtype == value.dtype and np.array_equal(array, value), "D41 packet changed")
        proof["tables"][name] = inventory(name, table)
    if build and not job.INPUTS.exists():
        base.write(job.INPUTS, proof)
    elif not build:
        committed(job.INPUTS)
    require(job.INPUTS.read_bytes() == base.encode(proof), "Changed D41 input registration")
    return proof


def frozen():
    check_path()
    spec = protocol()
    pin = committed(job.INPUTS)
    proof = json.loads(job.INPUTS.read_bytes())
    expected = signature(design(spec)[-1])
    require(
        proof == expected | {"tables": proof["tables"]} and set(proof["tables"]) == set(worker.ROWS),
        "Unregistered D41 inputs",
    )
    for name, n in worker.ROWS.items():
        entry = proof["tables"][name]
        require(
            entry["sha"] == base.sha(job.packet(name)) and entry["rows"] == n
            and entry["fields"] == sorted(worker.layout(name))
            and entry["prefixes"] == n // 16,
            "D41 packet provenance changed",
        )
    return pin
