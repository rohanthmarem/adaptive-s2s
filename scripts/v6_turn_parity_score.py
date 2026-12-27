from collections import defaultdict
from itertools import combinations

import numpy as np

from scripts import v6_prosem as ps
from scripts import v6_prosem_qwen_data as qd
from scripts import v6_prosem_qwen_report as classifier
from scripts import v6_prosem_report as probes
from scripts import v6_translate_corpus as cut
from scripts import v6_translate_metrics as metrics
from scripts import v6_translate_report as translate
from scripts import v6_turn_parity as study
from scripts import v6_turn_parity_infer as run


def interval(groups, values):
    values = np.array(values, dtype=float)
    if not len(groups) or values.shape != (len(groups),) or not np.isfinite(values).all():
        raise ValueError("Incomplete paired estimates")
    clusters, index = np.unique(groups, return_inverse=True)
    spec = study.SPEC["uncertainty"]
    weights = np.bincount(index)
    totals = np.bincount(index, weights=values)
    draw = np.random.default_rng(spec["seed"]).integers(
        len(clusters), size=(spec["replicates"], len(clusters))
    )
    estimate = totals[draw].sum(1) / weights[draw].sum(1)
    return {
        "estimate": float(values.mean()),
        "ci95": np.quantile(estimate, [0.025, 0.975]).tolist(),
        "clusters": len(clusters),
        "rows": len(values),
    }


def intent(panel, data):
    native = data["native"]
    expected = np.asarray(qd.CFG["choices"])[panel.y]
    correct = native == expected[:, None]
    both = correct[panel.i] & correct[panel.j]
    arms = {}
    for j, arm in enumerate(study.CONDITIONS):
        scores = data["scores"][:, j]
        result = classifier.native(panel, scores, native[:, j])
        if result["both"] != both[:, j].sum():
            raise ValueError("Inconsistent official letter decision")
        constrained = panel.scores(scores)
        arms[arm] = result | {
            "constrained_both": int(constrained["both"].sum()),
            "constrained_hits": int(constrained["correct"].sum()),
        }
    return paired(
        arms,
        native[:, 0] == native[:, 1],
        panel.predicates.tolist(),
        panel.predicates[panel.i].tolist(),
        both,
    )


def paired(arms, agreement, predicate, pairs, both):
    return {
        "by_arm": arms,
        "agreement": agreement,
        "predicate": predicate,
        "pair_predicate": pairs,
        "quality_delta": both[:, 1].astype(float) - both[:, 0],
    }


def translation(rows, data, tokenizer, stops):
    keys = defaultdict(list)
    for i, row in enumerate(rows):
        keys[row.text].append(i)
    if any(not 2 <= len(g) <= 4 or len({rows[i].predicate for i in g}) != 1 for g in keys.values()):
        raise ValueError("Missing or inconsistent alternate readings")
    pairs = [p for g in keys.values() for p in combinations(g, 2)]
    options = cut.options(rows)
    assignment = cut.assignment(rows)
    totals = {}
    both = []

    def decode(seq):
        return tokenizer.decode(seq, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    for j, name in enumerate(study.CONDITIONS):
        texts, limit = translate.translations({k: a[:, j] for k, a in data.items()}, decode, stops)
        scores = [
            [metrics.chrf(t, r) for r in refs] for t, refs in zip(texts, options, strict=True)
        ]
        decisions = [metrics.comparison(scores, a, b, assignment) for a, b in pairs]
        both.append([d["global"] for d in decisions])
        totals[name] = {
            "both": sum(both[-1]),
            "exchange": sum(d["opposite"] for d in decisions),
            "own_chrf": float(np.mean([s[k] for s, k in zip(scores, assignment, strict=True)])),
            "limited": sum(limit),
            "exact": sum(t.strip() == r.english for t, r in zip(texts, rows, strict=True)),
        }
    agreement = (data["generated"][:, 0] == data["generated"][:, 1]).all(axis=1) & (
        data["lengths"][:, 0] == data["lengths"][:, 1]
    )
    return paired(
        totals,
        agreement,
        [r.predicate for r in rows],
        [rows[i].predicate for i, _ in pairs],
        np.asarray(both).T,
    )


def retention(same, agreement):
    if same.shape != agreement.shape or not agreement[same].all():
        raise ValueError("Predictions changed despite equal inputs")
    return {
        "same": int(same.sum()),
        "different": int((~same).sum()),
        "same_decision_if_changed": int(agreement[~same].sum()),
    }


def report(observations):
    def pool(name):
        return np.concatenate([np.asarray(r[name]) for r, _ in observations.values()])

    def totals(items):
        labels = items["predicate"]
        delta = items["quality_delta"]
        return {
            "rows": len(labels),
            "pairs": len(delta),
            "same_answer": int(items["agreement"].sum()),
            "improved": int((delta > 0).sum()),
            "regressed": int((delta < 0).sum()),
        }

    names = ("predicate", "agreement", "quality_delta", "pair_predicate")
    aggregate = {k: pool(k) for k in names}
    return {
        "readers": {
            target: totals(r)
            | {"outcomes": r["by_arm"], "packets": retention(same, r["agreement"])}
            for target, (r, same) in observations.items()
        },
        "pooled": totals(aggregate),
        "agreement": interval(aggregate["predicate"].tolist(), aggregate["agreement"]),
        "stream_minus_offline_both": interval(
            aggregate["pair_predicate"].tolist(), aggregate["quality_delta"]
        ),
    }


def evaluate():
    from transformers import AutoTokenizer

    sources = {
        name: ps.committed(study.receipt(name)) for name in study.SPEC["locks"] if name != "test"
    }
    outputs = {
        task: {reader: run.predictions(task, reader) for reader in ps.SPEAKERS}
        for task in run.MODES
    }
    tokenizer = AutoTokenizer.from_pretrained(qd.TOKENIZER, local_files_only=True)
    stops = cut.sealed("inputs")["stops"]
    split = ps.partition(ps.workbook())
    metadata = ps.read("audio")
    identifiers, panels = probes.truth()
    all_intent = {}
    all_translation = {}
    for target in ps.SPEAKERS:
        rows = cut.ordered(split, target, "test", metadata)
        if not np.array_equal(
            [r.key(target) for r in rows], identifiers[target]
        ) or not np.array_equal([r.label for r in rows], panels[target].y):
            raise ValueError("Mismatched held panel")
        decisions, cover, same = outputs["intent"][target]
        if not cover.all():
            raise ValueError("Unscored intents")
        all_intent[target] = intent(panels[target], decisions), same
        generations, mask, equal = outputs["translation"][target]
        if not np.array_equal(
            study.translated([r.text for r in rows], study.INFERENCE["translation"]["groups"]), mask
        ):
            raise ValueError("Incorrect translation subset")
        subset = [r for r, included in zip(rows, mask, strict=True) if included]
        all_translation[target] = translation(subset, generations, tokenizer, stops), equal
    summary = report(all_intent)
    if any(summary["pooled"][k] != study.INFERENCE["intent"][k] for k in ("rows", "pairs")):
        raise ValueError("Missing paired intents")
    study.seal(
        "test", {"locks": sources, "intent": summary, "translation": report(all_translation)}
    )


if __name__ == "__main__":
    evaluate()
