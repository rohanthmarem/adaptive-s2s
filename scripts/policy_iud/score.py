import argparse
from collections import Counter

import numpy as np

from policy_iud import SPLIT, check, read, save, sha, stamp
from policy_iud.alignment import edits
from policy_iud.audio import recordings
from policy_iud.blocks import completed, panel, read_block
from policy_iud.capture import verify_mono
from policy_iud.catalog import bound, template, words
from policy_iud.options import CHOICES, KEY, REQUESTS, TRAIN, balance, checked
from policy_iud.predict import OOF, PREDICTIONS, TRAJECTORY, WEIGHTS
from policy_iud.protocol import CONDITIONS, DESIGN, LOCK, OUT, SCORES, SEAL, committed, verify
from policy_iud.respond import MODES, choose, correct_form
from policy_iud.ridge import EPS, pairs
from policy_iud.uncertainty import bootstrap, inference, measurements, summarize, totals

DETAIL = OUT / "detailed.json"


def verify_seal():
    committed(SEAL)
    seal = read(SEAL)
    for path, field in ((LOCK, "lock"), (WEIGHTS, "fit"), (PREDICTIONS, "margins"), (TRAJECTORY, "audit"), (OOF, "cv")):
        check(path, seal[field])
    if seal["mono"] != verify_mono() or any(
        completed(stage) != seal[stage] for stage in ("v5", "guided", "gamma", "asr", "features")
    ):
        raise ValueError("Changed capture or input")
    ids = [r["id"] for r in recordings()]
    with np.load(PREDICTIONS, allow_pickle=False) as scores:
        if scores["id"].tolist() != ids or stamp(ids) != seal["order"]:
            raise ValueError("Predictions do not match recordings")
        data = {key: scores[key] for key in scores.files if key != "id"}
    return ids, data, seal


def labels_for(ids):
    groups = {"fit": checked(TRAIN), **checked(KEY)}
    requests = checked(REQUESTS)
    balance(groups)
    _, matrix, common = bound()
    if set(groups) != set(matrix) or set(groups) != {"fit", "new_speaker", "new_instruction", "blind"}:
        raise ValueError("Stratum mismatch")
    ordinal = {}
    for name, rows in matrix.items():
        if len(groups[name]) != len(rows):
            raise ValueError("Count mismatch")
        for speaker, instruction, reading, key in rows:
            item = groups[name][key]
            if (
                item["speaker"] != stamp(speaker) or item["family"] != stamp(template(common[instruction]))
                or requests[key] != item["word_id"] or requests[key] != stamp(words(common[instruction]))
                or key in ordinal
            ):
                raise ValueError("Changed template, speaker or pairing")
            ordinal[key] = reading
    if set(ordinal) != set(ids):
        raise ValueError("Not every recording was scored")
    groups.pop("fit")
    return groups, np.asarray([requests[k] for k in ids]), np.asarray([ordinal[k] for k in ids])


def prepare_inputs(gold, catalog):
    heard, lengths, errors, references = [], [], [], []
    for i, batch in enumerate(panel()):
        with read_block("asr", i, batch) as block:
            heard.extend(words(str(t)) for t in block["text"])
    for key, observed in zip(gold, heard, strict=True):
        reference = catalog[key]["words"]
        references.append(len(reference))
        errors.append(edits(reference, observed)[-1][-1])
    lengths.extend(r["frames"] / 48000 for r in recordings())
    return np.asarray(lengths), np.asarray(errors), np.asarray(references), heard


def view(data, condition, gold):
    prefix = condition + "__"
    scores = {key[len(prefix):]: x for key, x in data.items() if key.startswith(prefix)}
    keys = scores.pop("keys")
    status = scores.pop("status")
    if set(status) - {"ok", "empty", "timing", "unresolved"}:
        raise ValueError("Invalid coverage status")
    if condition != "recognized" and not np.array_equal(keys, gold):
        raise ValueError("Shared transcripts changed")
    if any(x.shape != gold.shape or not np.isfinite(x).all() for x in scores.values()):
        raise ValueError("Missing or invalid margin")
    good = (keys == gold) & (status == "ok")
    return scores, keys, status, good


def asr_audit(table, inputs, reference, observed, gold):
    lengths, errors, counts, heard = inputs
    scores, keys, status, valid = observed
    a, b = table.positive, table.negative
    idx = table.indices()
    clean = idx[errors[idx] == 0]
    if any(not np.array_equal(scores[k][clean], x[clean]) for k, x in reference[0].items()):
        raise ValueError("Recognition route changed a perfectly transcribed prediction")
    if not np.array_equal(keys[clean], gold[clean]):
        raise ValueError("Exact catalog retrieval failed")
    return {
        "word_errors": int(errors[idx].sum()), "words": int(counts[idx].sum()), "exact": len(clean),
        "exact_pairs": int(((errors[a] == 0) & (errors[b] == 0)).sum()),
        "identical_transcript_pairs": sum(heard[i] == heard[j] for i, j in zip(a, b, strict=True)),
        "template_correct": int((keys[idx] == gold[idx]).sum()),
        "template_incorrect": int(((keys[idx] != gold[idx]) & (keys[idx] != "")).sum()),
        "aligned_correct": int(valid[idx].sum()),
        "status": dict(Counter(status[idx].tolist())),
    }


def readbacks(table, catalog, gold, view_data, candidate):
    scores, keys, status, _ = view_data
    selected = scores[candidate]
    checks = Counter()
    for correct, indices in enumerate((table.positive, table.negative)):
        for i in indices:
            if status[i] != "ok":
                checks["unavailable"] += 1
                continue
            entry = catalog[keys[i]]
            reversed_entry = entry | {"options": entry["options"][::-1]}
            for mode in MODES:
                index, output = choose(entry, selected[i], mode)
                if not correct_form(entry, index, output, mode):
                    raise ValueError("Invalid readback")
                checks["rendered"] += 1
                if keys[i] == gold[i] and index == correct:
                    checks["correct_" + mode] += 1
                if choose(entry, selected[i], mode, allow=()) != (None, ""):
                    raise ValueError("No-action instruction violated")
                checks["no_action"] += 1
                alternative, other = choose(entry, selected[i], mode, allow=(1 - index,))
                if alternative == index or not correct_form(entry, alternative, other, mode):
                    raise ValueError("Explicit choice ignored")
                checks["contradictory_choice"] += 1
                if abs(selected[i]) > EPS:
                    swapped, reply = choose(reversed_entry, -selected[i], mode)
                    if swapped != 1 - index or not correct_form(reversed_entry, swapped, reply, mode):
                        raise ValueError("Presentation order changed action")
                    checks["nontie_reversal"] += 1
    return dict(checks)


def sensitivities(table, inputs, ordinal):
    length, errors, _, _ = inputs
    a, b = table.positive, table.negative
    first = np.where(ordinal[a] == 1, a, b)
    second = np.where(ordinal[a] == 1, b, a)
    if not (ordinal[first] == 1).all() or not (ordinal[second] == 2).all():
        raise ValueError("Missing alternative author ordinal")
    masks = {
        "similar_duration": np.maximum(length[a], length[b]) <= 1.25 * np.minimum(length[a], length[b]),
        "both_exact_asr": (errors[a] == 0) & (errors[b] == 0),
        "first_author_option_zero": ordinal[a] == 1,
        "first_author_option_one": ordinal[a] == 2,
        "author_first_longer": length[first] > length[second],
        "author_second_not_shorter": length[first] <= length[second],
    }
    return masks, {
        "author_first_longer": int((length[first] > length[second]).sum()),
        "author_duration_ratio_median": float(np.median(length[first] / length[second])),
    }


def arm_panel(table, typed, contender, seed):
    margins, _, _, valid = typed
    raw = {name: measurements(table, values, valid) for name, values in margins.items()}
    all_swapped = np.ones(len(table), dtype=bool)
    subset = np.random.default_rng(seed + 2).permutation(len(table)) < len(table) // 2
    raw["within_pair_exchange"] = measurements(table, margins[contender], valid, all_swapped)
    raw["balanced_independent_exchange"] = measurements(table, margins[contender], valid, subset)
    for key, other in (("clock", "rest"), ("rest", "clock")):
        partial = margins["component_" + key].copy()
        a, b = table.positive, table.negative
        partial[a], partial[b] = partial[b], partial[a]
        raw["exchange_" + key] = measurements(table, partial + margins["component_" + other], valid)
    if any(not np.array_equal(x, raw["words"][k]) for k, x in raw["drop_all_acoustic_input"].items()):
        raise ValueError("Cue-free selections must be constant for identical words")
    return raw


def analyze(table, catalog, gold, ordinal, inputs, typed, seal, seed, primary):
    left, right = seal["contender"], seal["comparator"]
    report = {
        "pairs": len(table), "actors": len(np.unique(table.speaker)), "families": len(np.unique(table.family)),
        "asr": asr_audit(table, inputs, typed["shared"], typed["recognized"], gold),
    }
    slices, report["duration"] = sensitivities(table, inputs, ordinal)
    report["conditions"] = {}
    if primary:
        weights = bootstrap(table, seed)
    for condition, data in typed.items():
        raw = arm_panel(table, data, left, seed)
        readback = readbacks(table, catalog, gold, data, left)
        summary = {name: totals(values) for name, values in raw.items()}
        if any(readback.get("correct_" + mode, 0) != summary[left]["correct"] for mode in MODES):
            raise ValueError("Chosen action differs from readback")
        row = {
            "totals": summary, "scripted": readback,
            "slices": {
                name: {"pairs": int(mask.sum()), left: totals(raw[left], mask), right: totals(raw[right], mask)}
                for name, mask in slices.items()
            },
        }
        if primary:
            row["effect"] = inference(table, weights, raw[left], raw[right])
            row["other_effects"] = {
                arm: summarize(table, weights, raw[left], raw[arm])
                for arm in ("hand", "timing", "v5", "guided", "shuffle_train", "words", "independent_seeded_choice")
            }
        report["conditions"][condition] = row
    return report


def concise(panel, primary):
    result = {k: v for k, v in panel.items() if k != "conditions"}
    result["conditions"] = {}
    for condition, details in panel["conditions"].items():
        row = {
            "columns": ["both", "order", "correct", "coverage", "tie"],
            "arms": {key: [values[k] for k in ("both", "order", "correct", "coverage", "tie")]
                     for key, values in details["totals"].items()},
        }
        if primary:
            row["contender_effect"] = details["effect"]
            row["scripted_checks"] = details["scripted"]
            if condition in {"shared", "recognized"}:
                row["sensitivity"] = details["slices"]
        result["conditions"][condition] = row
    return result


def score():
    ids, margins, seal = verify_seal()
    groups, gold, ordinal = labels_for(ids)
    catalog = checked(CHOICES)
    spec = read(DESIGN)
    main = spec["task"]["primary"]
    seed = spec["estimation"]["seed"]
    inputs = prepare_inputs(gold, catalog)
    views = {condition: view(margins, condition, gold) for condition in CONDITIONS}
    details = {}
    for name, labels in groups.items():
        table = pairs(ids, labels)
        if len(table) != read(SPLIT)["strata"][name]["pairs"]:
            raise ValueError("Incorrect held denominator")
        details[name] = analyze(table, catalog, gold, ordinal, inputs, views, seal, seed, name == main)
    save(DETAIL, details)
    condensed = {
        "seal": sha(SEAL), "details": sha(DETAIL), "design": sha(DESIGN),
        "contender": seal["contender"], "comparator": seal["comparator"],
        "primary": main, "condition": spec["primary_condition"],
        "all_pairs_accounted": sum(row["pairs"] for row in details.values()),
        "held": {name: concise(row, name == main) for name, row in details.items()},
    }
    save(SCORES, condensed)
    print("scored", sha(SCORES), condensed["all_pairs_accounted"], "held pairs", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("verify",))
    parser.parse_args()
    committed(SCORES)
    verify()
    score()


if __name__ == "__main__":
    main()
