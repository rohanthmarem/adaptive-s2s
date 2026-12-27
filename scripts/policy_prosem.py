import hashlib
import json
import math
from collections import defaultdict
from itertools import combinations
from numbers import Integral, Real
from pathlib import Path

LABELS = ("s", "yn", "wh", "rq", "c", "r", "rc")
ARMS = ("selected", "duration", "no_pitch", "initial", "final", "pitch")
READERS = ("FEMALE", "MALE")
SIZES = {"train": 1835, "dev": 441, "test": 1276}
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out/policy/prosem"
EXP = ROOT / "experiments/policy/prosem"
DESIGN = EXP / "design.json"
PLAN = ROOT / "experiments/encoder_v6/prosem_plan.json"
FRAMES = ROOT / "out/encoder_v6/prosem/frames"
MANIFESTS = {"dev": EXP / "selection.json", "test": EXP / "predictions.json"}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint(values):
    return hashlib.sha256(json.dumps(values, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def output_path(speaker, split, arm):
    if speaker not in READERS or split not in MANIFESTS or arm not in ARMS:
        raise ValueError("Unknown reader, prediction split or comparator")
    suffix = "" if arm == "selected" else "_" + arm
    return OUT / f"{speaker}_{split}{suffix}.npz"


def load_predictions(speaker, split="test", *, arm="selected"):
    import numpy as np

    path = output_path(speaker, split, arm)
    record = read(MANIFESTS[split])
    if record["labels"] != list(LABELS) or record["exports"][path.name]["sha256"] != digest(path):
        raise ValueError("Unregistered or changed predictions")
    if split == "test" and record["selection"] != digest(MANIFESTS["dev"]):
        raise ValueError("Changed source selection")
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != {"keys", "logits"}:
            raise ValueError("Unexpected prediction fields")
        keys, logits = data["keys"], data["logits"]
    count = SIZES[split]
    if (
        keys.dtype != np.dtype("U64") or keys.shape != (count,) or len(set(keys.tolist())) != count
        or fingerprint(keys.tolist()) != record["exports"][path.name]["key_order"]
        or logits.dtype != np.float32 or logits.shape != (count, len(LABELS)) or not np.isfinite(logits).all()
    ):
        raise ValueError("Invalid keys or seven-class logits")
    return keys, logits


def vector(x):
    return x.tolist() if hasattr(x, "tolist") else list(x)


def check_targets(keys, labels, groups):
    if not keys or not len(keys) == len(labels) == len(groups) or len(set(keys)) != len(keys):
        raise ValueError("Expected exactly one intent for each unique recording")
    scripts = defaultdict(list)
    for i, (key, target, group) in enumerate(zip(keys, labels, groups, strict=True)):
        if not isinstance(key, str) or not key or not isinstance(group, str) or not group:
            raise ValueError("Recording and script identifiers must be nonempty strings")
        if isinstance(target, bool) or not isinstance(target, Integral) or not 0 <= target < len(LABELS):
            raise ValueError("Expected a seven-way intent code")
        scripts[group].append(i)
    for indices in scripts.values():
        if not 2 <= len(indices) <= 4 or len({labels[i] for i in indices}) != len(indices):
            raise ValueError("A script must have two to four distinct readings")
    return scripts


def pair_counts(records):
    count = len(records)
    scores, correct, restricted, exchanged = zip(*records, strict=True)
    wins, ties = scores.count(1), scores.count(.5)
    both, strict, swapped = sum(correct), sum(restricted), sum(exchanged)
    return {
        "pairs": count, "ordered": wins, "ties": ties, "both_correct": both,
        "concordance": (wins + .5 * ties) / count, "both_accuracy": both / count,
        "conditional_both_correct": strict, "conditional_both_accuracy": strict / count,
        "exchanged_both_correct": swapped, "delta_vs_exchange": (both - swapped) / count,
    }


def score_intents(truth_keys, labels, groups, prediction_keys, logits, *, lengths=None):
    keys, targets, script_ids = map(vector, (truth_keys, labels, groups))
    if keys != vector(prediction_keys):
        raise ValueError("Predictions must retain the reference key order")
    scripts = check_targets(keys, targets, script_ids)
    frames = vector(lengths) if lengths is not None else None
    if frames is not None and (len(frames) != len(keys) or any(
        not isinstance(n, Integral) or n <= 0 or n % 4 for n in frames
    )):
        raise ValueError("Expected frame lengths in complete four-frame ticks")
    scores = vector(logits)
    if len(scores) != len(keys) or any(
        len(row) != len(LABELS) or any(
            isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) for value in row
        ) for row in scores
    ):
        raise ValueError("Expected one finite seven-class score vector per recording")
    decisions = [max(range(len(LABELS)), key=row.__getitem__) for row in scores]
    matrix = [[0] * len(LABELS) for _ in LABELS]
    for reference, prediction in zip(targets, decisions, strict=True):
        matrix[reference][prediction] += 1
    classes = {}
    for i, label in enumerate(LABELS):
        n = sum(matrix[i])
        assigned = sum(row[i] for row in matrix)
        correct = matrix[i][i]
        classes[label] = {
            "support": n, "predicted": assigned, "correct": correct,
            "precision": correct / max(1, assigned), "recall": correct / max(1, n),
            "f1": 2 * correct / max(1, n + assigned),
        }
    pairs, each_script, matched = [], [], []
    subsets = defaultdict(list)
    perfect = 0
    for indices in scripts.values():
        perfect += int(all(decisions[i] == targets[i] for i in indices))
        local = []
        for i, j in combinations(sorted(indices, key=targets.__getitem__), 2):
            a, b = targets[i], targets[j]
            left = float(scores[i][a]) - float(scores[i][b])
            right = float(scores[j][a]) - float(scores[j][b])
            credit = .5 if left == right else float(left > right)
            event = (
                credit, int(decisions[i] == a and decisions[j] == b), int(left > 0 and right < 0),
                int(decisions[j] == a and decisions[i] == b),
            )
            subsets[LABELS[a] + "_" + LABELS[b]].append(event)
            local.append(event)
            if frames is not None and abs(frames[i] - frames[j]) <= 4:
                matched.append(event)
        pairs.extend(local)
        each_script.append(pair_counts(local))
    return {
        "count": len(keys), "accuracy": sum(x["correct"] for x in classes.values()) / len(keys),
        "macro_f1": sum(x["f1"] for x in classes.values()) / len(LABELS),
        "macro_recall": sum(x["recall"] for x in classes.values()) / len(LABELS),
        "confusion_true_by_predicted": matrix, "classes": classes, **pair_counts(pairs),
        "scripts": len(scripts), "all_correct_scripts": perfect, "script_exact": perfect / len(scripts),
        "script_macro_concordance": math.fsum(r["concordance"] for r in each_script) / len(scripts),
        "script_macro_both": math.fsum(r["both_accuracy"] for r in each_script) / len(scripts),
        "intent_pairs": {k: pair_counts(v) for k, v in sorted(subsets.items())},
        "within_tick": pair_counts(matched) if matched else None,
    }


def score_readers(panels, *, lengths=None):
    if set(panels) != set(READERS):
        raise ValueError("Expected one evaluation per reader")
    by_reader = {}
    joined = [[] for _ in range(5)]
    combined = [] if lengths is not None else None
    for reader in READERS:
        fields = [vector(x) for x in panels[reader]]
        frames = vector(lengths[reader]) if lengths is not None else None
        by_reader[reader] = score_intents(*fields, lengths=frames)
        if combined is not None:
            combined.extend(frames)
        for i, field in enumerate(fields):
            joined[i].extend([reader + "/" + key for key in field] if i in (0, 2, 3) else field)
    return {"speakers": by_reader, "pooled": score_intents(*joined, lengths=combined)}


def paired_effect(panels, predicates, *, controls=None, replicates=10000, seed=93101):
    import numpy as np

    complete = score_readers(panels)["pooled"]
    by_predicate = defaultdict(lambda: [0, 0, 0])
    identities = []
    for reader in READERS:
        keys, labels, groups, _, logits = map(vector, panels[reader])
        local = vector(predicates[reader])
        if len(local) != len(keys) or any(not isinstance(x, str) or not x for x in local):
            raise ValueError("One predicate identifier required per evaluation recording")
        groups_by_key = check_targets(keys, labels, groups)
        expected = {}
        choices = [max(range(len(LABELS)), key=row.__getitem__) for row in logits]
        if controls is not None:
            ref_keys, ref_scores = map(vector, controls[reader])
            score_intents(keys, labels, groups, ref_keys, ref_scores)
            compared = [max(range(len(LABELS)), key=row.__getitem__) for row in ref_scores]
        for key, indices in groups_by_key.items():
            predicate = local[indices[0]]
            if any(local[i] != predicate for i in indices):
                raise ValueError("One script spans multiple predicates")
            expected[key] = (predicate, tuple(sorted(labels[i] for i in indices)))
            for i, j in combinations(indices, 2):
                baseline = (choices[j], choices[i]) if controls is None else (compared[i], compared[j])
                correct = (labels[i], labels[j])
                counts = by_predicate[predicate]
                counts[0] += 1
                counts[1] += int((choices[i], choices[j]) == correct)
                counts[2] += int(baseline == correct)
        identities.append(expected)
    if identities[0] != identities[1]:
        raise ValueError("The two readers must cover the same texts, predicates and alternatives")
    cells = np.array([by_predicate[key] for key in sorted(by_predicate)], dtype=np.int64)
    count, candidate, baseline = map(int, cells.sum(axis=0))
    if count != complete["pairs"] or candidate != complete["both_correct"]:
        raise ValueError("Incorrect paired denominator")
    if controls is None and baseline != complete["exchanged_both_correct"]:
        raise ValueError("Inconsistent exchange")
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(cells), size=(replicates, len(cells)))
    totals = cells[draws].sum(axis=1)
    effects = (totals[:, 1] - totals[:, 2]) / totals[:, 0]
    return {
        "predicates": len(cells), "paired_speakers": list(READERS),
        "pairs": count, "both_correct": candidate, "control_both_correct": baseline,
        "difference": (candidate - baseline) / count, "ci95": np.quantile(effects, [.025, .975]).tolist(),
        "replicates": replicates, "seed": seed,
    }
