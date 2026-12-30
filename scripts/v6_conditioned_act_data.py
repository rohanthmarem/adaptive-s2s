from __future__ import annotations

from itertools import product

import numpy as np

from scripts import v6_conditioned_act as reader
from scripts import v6_reasoning_acts_text as public
from scripts.v6_reasoning_acts_inputs import digest, validate_probs
from scripts.v6_reasoning_acts_panel import protocol


def training_examples():
    spec = protocol()
    language = spec["language"]
    examples = []
    for fold, pair in enumerate(spec["split"]["train"]["pairs"]):
        lines = [language["glosses"][index - 1] for index in pair]
        for pending, ready, reverse, mode in product(("approval", "review"), (0, 1), (False, True), language["modes"]):
            instructions = [language["preference"], language["negated"] if mode == "negated" else language["direct"]]
            if mode == "override":
                instructions.append(language["override"])
            facts = [language["facts"]["ready" if i == ready else pending].format(line) for i, line in enumerate(lines)]
            history = " ".join([*instructions, *(facts[::-1] if reverse else facts)])
            for index, line in enumerate(lines):
                dialogue = (language["system"], history, language["assistant"], line)
                messages = tuple(zip(public.ROLES, dialogue, strict=True))
                affirmative = (index == ready) != (mode == "negated")
                actions = (2, 2, 2) if mode == "override" else (2, 0 if affirmative else 1, 3)
                examples.append((messages, actions, fold))
    examples.sort(key=lambda row: public.identity(row[0]))
    texts, actions, folds = zip(*examples, strict=True)
    if len(set(texts)) != len(texts) or len(texts) != 144 or len({m[-1][1] for m in texts}) != 6:
        raise ValueError("Wrong training language panel")
    return texts, np.asarray(actions, np.int64), np.asarray(folds, np.int64)


def identities(texts):
    return np.frombuffer(b"".join(map(public.identity, texts)), np.uint8).reshape(len(texts), 32)


def diagnostics(conditional, targets):
    report = {}
    for arm, table in conditional.items():
        decisions = reader.choose(table)
        observed = np.take_along_axis(table, targets[..., None], axis=2).squeeze(-1)
        report[arm] = {
            "n": int(targets.size),
            "correct": int((decisions == targets).sum()),
            "ties": int((decisions == -1).sum()),
            "correct_by_act": (decisions == targets).sum(axis=0).tolist(),
            "brier": float(np.square(table - np.eye(4)[targets]).sum(axis=2).mean()),
            "log_loss": float(-np.log(np.maximum(observed, np.finfo(np.float64).tiny)).mean()),
        }
    return report


def train():
    texts, targets, folds = training_examples()
    oof = {name: np.empty((len(texts), 3, 4), np.float64) for name in reader.READERS}
    for fold in range(3):
        keep = folds != fold
        train_x = [texts[i] for i in np.flatnonzero(keep)]
        test_x = [texts[i] for i in np.flatnonzero(~keep)]
        queries = {row[-1] for row in train_x}
        if len(train_x) != 96 or len(test_x) != 48 or queries.intersection(row[-1] for row in test_x):
            raise ValueError("Unexpected training pair split")
        predictions = reader.predict(reader.fit(train_x, targets[keep]), test_x)
        for name, values in predictions.items():
            oof[name][~keep] = values
    model = reader.fit(texts, targets)
    stats = {
        "training": digest({"id": identities(texts), "targets": targets, "fold": folds}),
        "oof_predictions": digest(oof),
        "leave_pair_out": diagnostics(oof, targets),
        "resubstitution": diagnostics(reader.predict(model, texts), targets),
        "state_bytes": sum(x.nbytes for x in model.values()),
        "features": {name: len(model[name + ".weights"]) for name in reader.READERS},
    }
    return model, stats


def held_texts():
    spec = protocol()
    train = {spec["language"]["glosses"][i - 1] for pair in spec["split"]["train"]["pairs"] for i in pair}
    texts = tuple(row for row in public.public_prompts() if row[-1][1] not in train)
    if len(texts) != 96 or len({row[-1] for row in texts}) != 4:
        raise ValueError("Unexpected held text population")
    return texts


def counterparts(texts):
    lookup = {}
    for i, row in enumerate(texts):
        lookup.setdefault(row[:-1], []).append(i)
    other = np.empty(len(texts), np.int64)
    for pair in lookup.values():
        if len(pair) != 2 or texts[pair[0]][-1] == texts[pair[1]][-1]:
            raise ValueError("Expected one opposite query per history")
        other[pair] = pair[::-1]
    return other


def cross(model, texts, ids, full, light):
    if ids.dtype != np.uint8 or ids.shape != (len(full), 32) or len(set(map(bytes, ids))) != len(ids):
        raise ValueError("Invalid anonymous recording ids")
    valid = full.any(axis=1)
    validate_probs(full, valid)
    validate_probs(light, valid)
    conditional = reader.predict(model, texts)
    main = conditional["product"]
    prior = np.broadcast_to(np.full(3, 1 / 3), full.shape).copy()
    prior[~valid] = 0
    result = {
        "id": ids,
        "text_id": identities(texts),
        "marginal": reader.route(main, full),
        "hard_route": reader.route(main, full, hard=True),
        "no_audio": reader.route(main, prior),
        "light_marginal": reader.route(main, light),
        "opposite_query": reader.route(main[counterparts(texts)], full),
    }
    for name, table in conditional.items():
        result["conditional." + name] = table
        if name != "product":
            result[name] = reader.route(table, full)
    return result
