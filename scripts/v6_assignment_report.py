import argparse
from collections import defaultdict

import numpy as np

from scripts import run_v6_assignment as runner
from scripts import v6_contrast_report as previous
from scripts import v6_prosem as ps
from scripts import v6_prosem_audio as audio
from scripts import v6_prosem_qwen_data as qd
from scripts import v6_translate_corpus as corpus
from scripts import v6_translate_metrics as metrics
from scripts import v6_translate_report as baseline

PLAN = runner.PLAN
PAD = PLAN["frozen"]["pad"]
STUDIES = PLAN["studies"]
HISTORICAL = PLAN["measure"]["prior_arms"]
ALL = [*PLAN["arms"], *HISTORICAL]


def check_fit(info, selection, arm, source, target, study):
    previous.check_fit(info, selection, arm, source, target)
    amount = 0.0 if arm == "base" else PLAN["training"]["weighted"]
    if (
        info["seed"] != PLAN["study_seeds"][study]
        or info["lambda"] != amount
        or info["assignment_pairs"] <= 0
    ):
        raise ValueError("Unregistered seed, objective or empty pairs")


def verified(study, job, stamp):
    record = runner.outputs(study, job, stamp)
    folder = runner.result(study, job)
    expected = set()
    studies = set()
    base = corpus.sealed("inputs")
    reference = previous.data.sealed("representation_predictions")
    if record["lm_parameters"] != reference["lm_parameters"]:
        raise ValueError("Changed frozen decoder size")
    for speaker in ps.SPEAKERS:
        source = ps.other(speaker)
        _, choices = baseline.input_table(base, speaker, "bytes")
        counts = (choices[:, :, 0] != PAD).sum(1)
        training = set()
        for arm in STUDIES[study]:
            key = f"{source}_{arm}"
            name = key + ".npz"
            expected.update((name, key + ".pt"))
            studies.add(key)
            arrays = audio.load(folder / name, record["outputs"][name])
            info = record["studies"][key]
            selection = baseline.choose(arrays.pop("validation"), ps.DATA["splits"]["dev"]["rows"])
            check_fit(info, selection, arm, source, speaker, study)
            width = PLAN["arms"][arm][0]
            control = "pitch" if width == "small" else width
            prior = reference["studies"][f"{source}_{control}"]
            if info["parameters"] != prior["parameters"] or any(
                info[k] != prior[k] for k in ("branch_tokens", "branch_rows", "targets")
            ):
                raise ValueError("Wrong bridge capacity or different reference tokens")
            training.add(info["assignment_pairs"])
            baseline.validate(
                arrays, counts, PAD, stamp["stops"], PLAN["decoding"]["max_new_tokens"]
            )
            previous.check_ties(choices, arrays["logp"])
        if len(training) != 1:
            raise ValueError("Unequal assignment training counts")
    if expected != set(record["outputs"]) or studies != set(record["studies"]):
        raise ValueError("Missing or extraneous assignment artifacts")
    return record


def archives(stamp):
    locked = {study: runner.sealed(study + "_predictions") for study in STUDIES}
    counts = defaultdict(set)
    files = {}
    for study, record in locked.items():
        if verified(study, record["job"], stamp) != record:
            raise ValueError("Changed assignment predictions")
        files[study] = (runner.result(study, record["job"]), record)
        for info in record["studies"].values():
            counts[info["source"]].add(info["assignment_pairs"])
    if set(counts) != set(ps.SPEAKERS) or any(len(c) != 1 for c in counts.values()):
        raise ValueError("Inconsistent assignment counts")
    return files


def gate(effects, pooled, readers, trials):
    if set(trials) != set(STUDIES) or set(readers) != set(ps.SPEAKERS):
        raise ValueError("Expected all starts and speakers")
    required = PLAN["measure"]["required"]
    stable = 0
    for trial in trials.values():
        panel = trial["pooled"]
        stable += all(
            panel["joint"]["free"]["global"] > panel[k]["free"]["global"]
            for k in ("base", "shuffled")
        )
    checks = {
        "lower_positive": all(effects[k]["global"]["ci"][0] > 0 for k in required),
        "words_positive": all(effects[k]["words"]["delta"] > 0 for k in required),
        "quality": pooled["joint"]["free"]["mean_chrf"] + 0.01
        >= pooled["base"]["free"]["mean_chrf"],
        "both_readers": all(
            r["joint"]["free"]["global"] > r["shuffled"]["free"]["global"] for r in readers.values()
        ),
        "two_starts": stable >= 2,
    }
    added = {
        k: effects["joint_minus_" + k]["global"]["ci"][0] > 0
        for k in ("pitch", "permute", "continued", "small")
    }
    passed = all(checks.values())
    return {
        "passed": passed,
        "checks": checks,
        "positive_starts": stable,
        "capacity_checks": added,
        "capacity": passed and all(added.values()),
    }


def evaluate(folder, record, speaker, arm, rows, tokenizer, stamp, specials):
    name = f"{ps.other(speaker)}_{arm}.npz"
    arrays = audio.load(folder / name, record["outputs"][name])
    translations, limits = baseline.translations(arrays, tokenizer.decode, stamp["stops"])
    summary, decisions = metrics.grade(rows, translations, arrays["logp"], limits)
    summary["free"]["special"] = int(np.isin(arrays["generated"], specials).any(1).sum())
    if summary["pairs"] != len(decisions):
        raise ValueError("Missing comparisons")
    return summary, decisions


def combine(panels):
    return {a: baseline.combine([p[a] for p in panels]) for a in ALL}


def ground_truth(tokenizer):
    split = ps.partition(ps.workbook())
    ref = ps.read("audio")
    tables = corpus.sealed("inputs")
    for speaker in ps.SPEAKERS:
        rows = corpus.ordered(split, speaker, "test", ref)
        groups, choices = baseline.input_table(tables, speaker, "bytes")
        if not np.array_equal(groups, np.unique([r.text for r in rows], return_inverse=True)[1]):
            raise ValueError("Unknown row order")
        for texts, ids in zip(corpus.options(rows), choices, strict=True):
            observed = tuple(tokenizer.decode(x[x != PAD].tolist()) for x in ids if x[0] != PAD)
            if texts != observed:
                raise ValueError("Translation options changed")
        yield speaker, rows


def validate_panel(pooled, repeats):
    design = PLAN["data"]
    if set(pooled) != set(ALL) or any(
        p["pairs"] != design["held_pairs"] * repeats or p["rows"] != design["held_rows"] * repeats
        for p in pooled.values()
    ):
        raise ValueError("Incomplete speaker or study")


def score():
    from transformers import AutoTokenizer

    stamp = runner.inputs()
    files = archives(stamp)
    historical = previous.archives(previous.data.inputs())
    earlier = previous.data.sealed("test")
    if stamp["tokenizer"] != qd.vocabulary_pins() or any(
        metrics.SPEC[k] != PLAN["measure"][k] for k in ("seed", "draws", "quality")
    ):
        raise ValueError("Different tokenizer or comparison rules")
    tokenizer = AutoTokenizer.from_pretrained(qd.TOKENIZER, local_files_only=True)
    specials = sorted(set(tokenizer.all_special_ids) - set(stamp["stops"]) - {PAD})
    trials = {s: {"speakers": {}, "seed": PLAN["study_seeds"][s]} for s in STUDIES}
    pairs = defaultdict(list)
    for speaker, rows in ground_truth(tokenizer):
        reference = {}
        for arm in HISTORICAL:
            summary, decisions = evaluate(
                *historical[arm], speaker, arm, rows, tokenizer, stamp, specials
            )
            if summary != earlier["speakers"][speaker][arm]:
                raise ValueError("Prior scores did not reproduce")
            reference[arm] = summary, decisions
        for study in STUDIES:
            one = {}
            for arm in ALL:
                if arm in HISTORICAL:
                    value, items = reference[arm]
                else:
                    value, items = evaluate(
                        *files[study], speaker, arm, rows, tokenizer, stamp, specials
                    )
                one[arm] = value
                pairs[arm].extend(items)
            trials[study]["speakers"][speaker] = one
    for trial in trials.values():
        trial["pooled"] = combine(trial["speakers"].values())
        validate_panel(trial["pooled"], 1)
    readers = {
        speaker: combine([t["speakers"][speaker] for t in trials.values()])
        for speaker in ps.SPEAKERS
    }
    pooled = combine(readers.values())
    validate_panel(pooled, len(STUDIES))
    effects = {}
    for key in PLAN["measure"]["required"] + PLAN["measure"]["secondary"]:
        a, b = key.split("_minus_")
        comparison = metrics.compare(pairs[a], pairs[b], draws=PLAN["measure"]["draws"])
        if (
            comparison["predicates"] != PLAN["data"]["held_predicates"]
            or comparison["pairs"] != pooled["joint"]["pairs"]
        ):
            raise ValueError("Wrong cluster count")
        effects[key] = comparison
    return {
        "gate": gate(effects, pooled, readers, trials),
        "studies": trials,
        "pooled": pooled,
        "unique_pairs": PLAN["data"]["held_pairs"],
        "historical_repeats": len(STUDIES),
        "speakers": readers,
        "comparisons": effects,
        "locks": {k: ps.committed(runner.receipt(k + "_predictions")) for k in STUDIES},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", nargs=2, metavar=("STUDY", "JOB"))
    mode.add_argument("--score", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        study, job = args.freeze
        record = verified(study, job, runner.inputs())
        runner.seal(study + "_predictions", record)
        print(study, job, len(record["outputs"]))
    else:
        report = score()
        if args.verify:
            if report != runner.sealed("test"):
                raise ValueError("Different assignment results")
        else:
            runner.seal("test", report)
        print(report["gate"])
        for key, trial in report["studies"].items():
            print(key, {k: v["free"]["global"] for k, v in trial["pooled"].items()})
