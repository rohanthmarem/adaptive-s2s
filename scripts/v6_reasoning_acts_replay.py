from __future__ import annotations

from itertools import product

import numpy as np

from scripts import v6_reasoning_acts_text as text
from scripts.v6_reasoning_acts_panel import protocol


def _visible_answers():
    outcomes = np.full((10, 3, 24), -1, np.int8)
    lines = [s for pair in text.PAIRS for s in pair]
    for messages in text.public_prompts():
        history, line = messages[1][1], messages[3][1]
        intro, first, first_fact, second, second_fact = history.split('"')
        index = lines.index(line)
        if {first, second} != set(text.PAIRS[index // 2]):
            raise ValueError("Unexpected phrasebook pair")
        incomplete = int("still awaits review" in history)
        assigned = lines.index(first if first_fact.strip() == text.READY else second) % 2
        reverse = lines.index(first) % 2
        mode = 2 if text.OVERRIDE in intro else int(text.NEGATED in intro)
        context = 12 * incomplete + 6 * assigned + 3 * reverse + mode
        fact = first_fact if first == line else second_fact
        yes = "has approval" in fact and "has been reviewed" in fact
        if mode == 1:
            yes = not yes
        if (outcomes[index, :, context] != -1).any():
            raise ValueError("Repeated visible-language cell")
        words = ("Okay",) * 3 if mode == 2 else ("Okay", "Yes" if yes else "No", "Check")
        outcomes[index, :, context] = [text.WORDS.index(w) for w in words]
    if (outcomes == -1).any():
        raise ValueError("Missing independent answer")
    return outcomes


def _best(logits):
    if logits.ndim == 4:
        logits = ((logits[0] + logits[1]) + logits[2]) / np.float32(3)
    ranks = logits.argsort(axis=-1)
    high = np.take_along_axis(logits, ranks[..., -2:], axis=-1)
    return np.where(high[..., 0] == high[..., 1], -1, ranks[..., -1]).astype(np.int8)


def _index(predictions, key):
    where = {row.tobytes(): i for i, row in enumerate(predictions["id"])}
    label = {k.tobytes(): int(v) for k, v in zip(key["id"], key["act"], strict=True)}
    by_cell = {}
    for i, opaque in enumerate(key["bank_id"]):
        identifier = opaque.tobytes()
        cell = int(key["actor"][i]), int(key["phrase"][i]), label[identifier]
        if cell in by_cell:
            raise ValueError("Ambiguous replay grid")
        by_cell[cell] = where[identifier], bool(key["valid"][i]), bool(key["native"][i])
    spec = protocol()["split"]["held"]
    actors = range(spec["start"], spec["stop"])
    phrases = [p for pair in spec["pairs"] for p in pair]
    if len(by_cell) != len(where) or len(where) != len(label) or len(where) != spec["rows"]:
        raise ValueError("Changed replay membership")
    rows, flags = [], []
    for actor, phrase in product(actors, phrases):
        triplet = [by_cell[actor, phrase, act] for act in range(3)]
        if len({cell[1:] for cell in triplet}) != 1:
            raise ValueError("Nonuniform replay flags")
        rows.append([cell[0] for cell in triplet])
        flags.append((actor, phrase, *triplet[0][1:]))
    return np.array(rows), np.array(flags).T


def _check(bits, included, actors, saved):
    numerator = bits.reshape(len(bits), -1).sum(1) * included
    denominator = bits.reshape(len(bits), -1).shape[1] * included
    wins = np.bincount(actors, weights=numerator)
    size = np.bincount(actors, weights=denominator)
    values = wins[size > 0] / size[size > 0]
    if (
        saved["correct"] != int(numerator.sum()) or saved["n"] != int(denominator.sum())
        or abs(saved["mean"] - values.mean()) > 1e-12
    ):
        raise ValueError("Disagreement with independent count")
    return values


def _intervals(scores, reference):
    spec = protocol()["evaluation"]
    generator = np.random.Generator(np.random.PCG64(spec["bootstrap_seed"]))
    diffs = np.column_stack([scores["continuous"] - scores[k] for k in reference])
    n = len(diffs)
    samples = np.empty((spec["draws"], len(reference)))
    for offset in range(0, len(samples), 200):
        block = samples[offset:offset + 200]
        votes = generator.integers(0, n, size=(len(block), n))
        groups = votes + np.arange(len(block))[:, None] * n
        weights = np.bincount(groups.ravel(), minlength=groups.size).reshape(votes.shape)
        block[:] = (weights @ diffs) / n
    quantiles = np.percentile(samples, [2.5, 97.5], axis=0)
    for i, (arm, effect) in enumerate(reference.items()):
        if (
            not np.allclose(quantiles[:, i], effect["interval"], rtol=0, atol=1e-12)
            or abs(diffs[:, i].mean() - effect["gain"]) > 1e-12
        ):
            raise ValueError(f"Paired effect mismatch for {arm}")


def reconcile(predictions, key, reference):
    rows, (actors, phrases, valid, native) = _index(predictions, key)
    truth = _visible_answers()[phrases - 1]
    choices = {
        name: _best(array)[rows] for name, array in predictions.items()
        if name not in ("id", "full", "light")
    }
    choices["question_statement_exchange"] = choices["continuous"][:, [1, 0, 2]]
    choices["oracle_act"] = truth
    for route in ("light", "full"):
        selected = _best(predictions[route])[rows]
        decisions = np.take_along_axis(truth, np.maximum(selected, 0)[..., None], axis=1)
        decisions[(selected < 0)[..., None] & (np.arange(24) % 3 != 2)] = -1
        choices["parsed_" + route] = decisions
    ordered = np.asarray([sorted(group, key=lambda i: bytes(predictions["id"][i])) for group in rows])
    if not np.array_equal(
        predictions["cyclic_audio"][:, ordered], predictions["continuous"][:, ordered[:, [1, 2, 0]]]
    ):
        raise ValueError("Cyclic donor identity mismatch")
    direct = np.array([[0, 6], [3, 9], [12, 18], [15, 21]])
    panels = {"full": np.ones_like(valid, bool), "complete": valid == 1, "native_complete": valid + native == 2}
    for name, include in panels.items():
        report = reference[name]
        if report["groups"] != int(include.sum()) * 4 or report["actors"] != len(set(actors[include])):
            raise ValueError("Replay denominator mismatch")
        if not include.any():
            continue
        metrics = report["metrics"]
        if set(metrics) != set(choices):
            raise ValueError("Replay arms differ")
        clusters = {}
        for arm, decisions in choices.items():
            good = (decisions == truth) & (valid[:, None, None] == 1)
            same = good[:, :2, direct].all(axis=(1, 3))
            negative = good[:, :2, direct + 1].all(axis=(1, 3))
            checks = {
                "strict4": same, "negated_strict4": negative,
                "strict6": good[:, :, direct].all(axis=(1, 3)),
                "both_polarities_strict8": same & negative,
                "override_all_three": good[:, :, 2::3].all(axis=1),
                "override_accuracy": good[:, :, 2::3], "all_actions": good,
                "statement_accuracy": good[:, 0, ::3], "question_accuracy": good[:, 1, ::3],
                "exclamation_accuracy": good[:, 2, ::3],
            }
            for key_name, bits in checks.items():
                score = _check(bits, include, actors, metrics[arm][key_name])
                if key_name == "strict4":
                    clusters[arm] = score
        _intervals(clusters, report["paired"])
    return {"panels": 3, "arms": len(choices), "triplets": len(rows), "actor_bootstrap": True, "verified": True}
