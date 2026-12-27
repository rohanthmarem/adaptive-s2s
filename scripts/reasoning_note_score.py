import argparse
import json
from collections import Counter, defaultdict

from reasoning_note_archive import ROOT, encode, require, sha, write
from reasoning_note_data import checksum, input_path, open_input
from reasoning_note_labels import domain, exposure, families, labels, people
from reasoning_note_metrics import (
    Table,
    contrast,
    gate_curve,
    groups_ci,
    hard_pairs,
    metrics,
    winners,
)
from reasoning_note_replay import (
    BUDGETS,
    FREEZE,
    LEXICAL,
    LOCK,
    PROTOCOL,
    VIEWS,
    artifacts,
    codes,
    committed,
    costs_for,
    location,
    methods,
    verify,
    view_rows,
)
from reasoning_note_retrieve import MIXES, terms, words


def counts_available(row, label, unit_costs):
    return row + sum(unit_costs[i] for i in label.core)


def compact(stats, keys):
    return {k: stats[k] for k in keys}


def key_label(view, kind, budget, arm):
    return "/".join((view, kind, str(budget), arm))


def merge_meeting(
    queries, labels_here, turns, units, costs, raw, focus, threshold, tag
):
    require(
        len(queries) == len(labels_here) and len(units) == len(turns),
        "Source or label length",
    )
    table = Table()
    cutoff = defaultdict(list)
    specific_total = 0
    costs_row = costs["attributed"]
    topics = [set(terms(words(u.text))) for u in units]
    emphasis = []
    for q, label in zip(queries, labels_here, strict=True):
        content = set(terms(words(q)))
        overlap = max((len(content & topics[i]) for i in label.core), default=0)
        negative = any(
            "not" in sequence
            or "no" in sequence
            or "never" in sequence
            or any(x.endswith("n't") for x in sequence)
            for sequence in (words(units[i].text) for i in label.core)
        )
        emphasis.append((overlap == 0, negative))
    for view in VIEWS:
        visible = len(view_rows(view, units, costs)[0])
        mode = "anonymous" if view == "anonymous" else "attributed"
        predictions = raw["views"][view]
        for i, (label, row) in enumerate(zip(labels_here, predictions, strict=True)):
            if not label.core or label.unmatched:
                continue
            kind = label.kind
            if kind == "general" and view != "attributed":
                continue
            if view == "half":
                kind = label.prefix_status(visible, turns)
            if kind == "specific" and view == "attributed":
                specific_total += 1
            require(set(row["rows"]) == set(methods()), "Missing method")
            for arm, picks in row["rows"].items():
                for budget, ids in zip(BUDGETS, picks, strict=True):
                    stat = metrics(label, ids, costs, i, budget, mode, visible)
                    table.add(key_label(view, kind, budget, arm), stat)
                    if view == "attributed" and kind == "specific":
                        if budget == 512 and arm in MIXES:
                            cutoff[arm].append((row["confidence"], stat["f1"]))
                        if arm in focus:
                            needed = counts_available(
                                costs["header"][i], label, costs_row
                            )
                            bucket = (
                                "fits_512"
                                if needed <= 512
                                else "fits_1536"
                                if needed <= 1536
                                else "over_1536"
                            )
                            cuts = [bucket, tag]
                            weak, negative = emphasis[i]
                            if weak:
                                cuts.append("no_direct_core_term")
                            if negative:
                                cuts.append("negated_core")
                            for group in cuts:
                                table.add(key_label("cuts", group, budget, arm), stat)
                    if (
                        arm in focus
                        and threshold is not None
                        and label.kind == "specific"
                    ):
                        returned = ids if row["confidence"] >= threshold else []
                        gated = (
                            stat
                            if returned
                            else metrics(label, [], costs, i, budget, mode, visible)
                        )
                        table.add(key_label("gated_" + view, kind, budget, arm), gated)
    pairs = hard_pairs(queries, labels_here)
    preds = raw["views"]["attributed"]
    for i, j in pairs:
        for arm in methods():
            for b, budget in enumerate(BUDGETS):
                comp = contrast(
                    labels_here[i],
                    labels_here[j],
                    preds[i]["rows"][arm][b],
                    preds[j]["rows"][arm][b],
                )
                table.add(key_label("pairs", "specific", budget, arm), comp)
    return table, cutoff, specific_total, len(pairs)


def collect(split, frozen=None):
    record = verify(split)
    mean = Table()
    query_counts = Counter()
    by_meeting = {}
    calib = defaultdict(list)
    primary = pairs = 0
    focus = {frozen["candidate"], frozen["comparison"], "latest"} if frozen else set()
    threshold = frozen["threshold"] if frozen else None
    for name, annotations, turns, inventory in labels(split):
        source = input_path(split, name)
        units, queries = open_input(source)
        costs = costs_for(source)
        predictions = json.loads((location(split) / source.name).read_bytes())
        require(predictions["sha256"] == sha(source), "Meeting join mismatch")
        tab, curve, size, paired = merge_meeting(
            queries,
            annotations,
            turns,
            units,
            costs,
            predictions,
            focus,
            threshold,
            domain(name),
        )
        primary += size
        pairs += paired
        query_counts.update(tab.counts)
        by_meeting[name] = {}
        for key, stats in tab.summary().items():
            mean.add(key, stats)
            if key.startswith("attributed/specific/"):
                by_meeting[name][key] = stats
        for arm, values in curve.items():
            if values:
                calib[arm].append(values)
    summary = mean.summary()
    scores = {
        arm: summary[key_label("attributed", "specific", 512, arm)] for arm in methods()
    }
    result = {
        "split": split,
        "prediction_sha256": checksum(record),
        "join_counts": dict(inventory),
        "primary_questions": primary,
        "pairs": pairs,
        "aggregates": {
            k: {"items": query_counts[k], "meetings": mean.counts[k], **v}
            for k, v in summary.items()
        },
    }
    if split == "val":
        candidate = winners(scores, MIXES)
        comparator = winners(scores, LEXICAL)
        threshold, curve = gate_curve(calib[candidate])
        result["selection"] = {
            "candidate": candidate,
            "comparison": comparator,
            "threshold": threshold,
        }
        result["gate_calibration"] = curve
    if split == "test":
        require(frozen is not None, "Unregistered selection")
        meetings, actors, _ = people()
        groups = families(split, meetings, actors)
        candidate = frozen["candidate"]
        selected = {}
        for other in ("latest", frozen["comparison"]):
            for budget in BUDGETS:
                current = key_label("attributed", "specific", budget, candidate)
                reference = key_label("attributed", "specific", budget, other)
                selected[f"{other}/{budget}"] = {
                    m: groups_ci(
                        {
                            k: s[current][m] - s[reference][m]
                            for k, s in by_meeting.items()
                        },
                        groups,
                    )
                    for m in ("f1", "recall", "precision")
                }
        passed = all(
            v["f1"]["paired95"][0] > 0
            and v["recall"]["delta"] >= 0
            and v["precision"]["delta"] >= 0
            for k, v in selected.items()
            if k.endswith("/512")
        )
        result.update(
            paired=selected,
            admission=passed,
            selection={k: frozen[k] for k in ("candidate", "comparison", "threshold")},
            overlap=exposure(),
        )
    return result


def study_files():
    return sorted(
        f.stem.removeprefix("reasoning_note_")
        for f in (ROOT / "scripts").glob("reasoning_note_*.py")
    )


def freeze():
    committed(PROTOCOL)
    require(not LOCK.exists(), "Test already used")
    val = json.loads((location("val") / "metrics.json").read_bytes())
    training = json.loads((location("train") / "metrics.json").read_bytes())
    for split, result in (("val", val), ("train", training)):
        require(
            result["prediction_sha256"] == checksum(verify(split)),
            "Wrong evaluation results",
        )
    script_hashes = codes(study_files())
    plan = {
        "protocol": sha(PROTOCOL),
        "scripts": script_hashes,
        "inputs": artifacts("test"),
        "methods": list(methods()),
        **val["selection"],
        "train_sha256": checksum(training),
        "val_sha256": checksum(val),
    }
    write(FREEZE, encode(plan))
    print(sha(FREEZE), val["selection"])


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("stage", choices=("train", "val", "freeze", "test"))
    split = arg.parse_args().stage
    if split == "freeze":
        freeze()
        return
    frozen = committed(FREEZE) if split == "test" else None
    target = location(split) / "metrics.json"
    result = collect(split, frozen)
    write(target, encode(result))
    print(
        split,
        sha(target),
        result["primary_questions"],
        result.get("selection"),
        result.get("admission"),
        flush=True,
    )
    for arm in methods():
        stat = result["aggregates"][key_label("attributed", "specific", 512, arm)]
        print(
            arm,
            *[
                round(stat[k], 6)
                for k in ("f1", "recall", "precision", "hit", "total_tokens")
            ],
        )


if __name__ == "__main__":
    main()
