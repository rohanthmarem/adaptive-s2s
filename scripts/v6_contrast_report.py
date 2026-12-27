import argparse
from collections import defaultdict

import numpy as np

from scripts import run_v6_contrast as runner
from scripts import v6_contrast_data as data
from scripts import v6_prosem as ps
from scripts import v6_prosem_audio as audio
from scripts import v6_prosem_qwen_data as qd
from scripts import v6_translate_corpus as corpus
from scripts import v6_translate_metrics as metrics
from scripts import v6_translate_report as baseline

PLAN = data.PLAN
PAD = PLAN["frozen"]["pad"]


def check_fit(info, selection, arm, source, target):
    if (
        selection != (info["epoch"], info["validation"])
        or (info["arm"], info["source"], info["target"]) != (arm, source, target)
        or info["parameters"] <= 0
        or len(info["loss"]) != PLAN["training"]["epochs"]
        or not np.isfinite(info["loss"]).all()
        or min(info["loss"]) < 0
    ):
        raise ValueError("Wrong acoustic adapter or development selection")
    if arm != "uniform" and not (
        0 < info["branch_rows"] <= info["branch_tokens"] <= info["targets"]
        and info["branch_rows"] <= ps.DATA["splits"]["train"]["rows"]
    ):
        raise ValueError("Invalid counts of contrastive target tokens")


def check_ties(options, logp):
    for a in range(options.shape[1]):
        for b in range(a):
            same = np.all(options[:, a] == options[:, b], axis=1)
            if not np.array_equal(logp[same, a], logp[same, b]):
                raise ValueError("Identical translations should tie")


def verified(study, job, stamp):
    record = runner.outputs(study, job, stamp)
    folder = runner.result(study, job)
    expected, studies = set(), set()
    for speaker in ps.SPEAKERS:
        source = ps.other(speaker)
        groups, choices = baseline.input_table(corpus.sealed("inputs"), speaker, "bytes")
        counts = (choices[:, :, 0] != PAD).sum(1)
        training = set()
        for arm in PLAN["studies"][study] + PLAN["controls"][study]:
            key = f"{source}_{arm}"
            name = key + ".npz"
            expected.add(name)
            arrays = audio.load(folder / name, record["outputs"][name])
            if arm in PLAN["controls"][study]:
                baseline.invariant(arrays, groups)
            else:
                studies.add(key)
                expected.add(key + ".pt")
                info = record["studies"][key]
                chosen = baseline.choose(arrays.pop("validation"), ps.DATA["splits"]["dev"]["rows"])
                check_fit(info, chosen, arm, source, speaker)
                if arm != "uniform":
                    training.add(
                        tuple(info[k] for k in ("branch_tokens", "branch_rows", "targets"))
                    )
            baseline.validate(
                arrays, counts, PAD, stamp["stops"], PLAN["decoding"]["max_new_tokens"]
            )
            check_ties(choices, arrays["logp"])
        if len(training) != 1:
            raise ValueError("Changed contrastive targets across training arms")
    if expected != set(record["outputs"]) or studies != set(record["studies"]):
        raise ValueError("Missing or extra training artifacts")
    return record


def gate(effects, pooled, readers):
    required = PLAN["measure"]["required"]
    checks = {
        "lower_positive": all(effects[k]["global"]["ci"][0] > 0 for k in required),
        "words_positive": all(effects[k]["words"]["delta"] > 0 for k in required),
        "quality": pooled["focus"]["free"]["mean_chrf"] + 0.01
        >= pooled["uniform"]["free"]["mean_chrf"],
        "both_readers": all(
            readers[r]["focus"]["free"]["global"] > readers[r]["shuffled"]["free"]["global"]
            for r in ps.SPEAKERS
        ),
    }
    return {"passed": all(checks.values()), "checks": checks}


def archives(stamp):
    locked = {study: data.sealed(study + "_predictions") for study in PLAN["studies"]}
    files = {}
    counts = defaultdict(set)
    for study, record in locked.items():
        if record != verified(study, record["job"], stamp):
            raise ValueError("Changed speech translation artifacts")
        for arm in PLAN["studies"][study] + PLAN["controls"][study]:
            files[arm] = (runner.result(study, record["job"]), record)
        for info in record["studies"].values():
            if info["arm"] != "uniform":
                counts[info["source"]].add(
                    (info["branch_rows"], info["branch_tokens"], info["targets"])
                )
    if any(len(v) != 1 for v in counts.values()):
        raise ValueError("Mismatched training token counts")
    for study in corpus.PLAN["studies"]:
        parent = corpus.sealed(study + "_predictions")
        folder = baseline.runner.result(study, parent["job"])
        for arm in corpus.PLAN["studies"][study]:
            if arm in [*PLAN["measure"]["prior_arms"], "contour"]:
                files[arm] = (folder, parent)
    return files


def score():
    from transformers import AutoTokenizer

    stamp = data.inputs()
    files = archives(stamp)
    if stamp["tokenizer"] != qd.vocabulary_pins():
        raise ValueError("Changed translation vocabulary")
    tokenizer = AutoTokenizer.from_pretrained(qd.TOKENIZER, local_files_only=True)
    split = ps.partition(ps.workbook())
    ref = ps.read("audio")
    prior = corpus.sealed("test")
    specials = list(set(tokenizer.all_special_ids) - set(stamp["stops"]) - {PAD})
    readers = {}
    pairs = defaultdict(list)
    for speaker in ps.SPEAKERS:
        rows = corpus.ordered(split, speaker, "test", ref)
        groups, choices = baseline.input_table(corpus.sealed("inputs"), speaker, "bytes")
        if not np.array_equal(groups, np.unique([r.text for r in rows], return_inverse=True)[1]):
            raise ValueError("Unknown row order")
        for texts, ids in zip(corpus.options(rows), choices, strict=True):
            observed = tuple(tokenizer.decode(x[x != PAD].tolist()) for x in ids if x[0] != PAD)
            if texts != observed:
                raise ValueError("Translation choices changed")
        readers[speaker] = {}
        for arm, (folder, record) in files.items():
            name = f"{ps.other(speaker)}_{arm}.npz"
            arrays = audio.load(folder / name, record["outputs"][name])
            translations, limits = baseline.translations(arrays, tokenizer.decode, stamp["stops"])
            summary, decisions = metrics.grade(rows, translations, arrays["logp"], limits)
            summary["free"]["special"] = int(np.isin(arrays["generated"], specials).any(1).sum())
            if arm in ("text", "constant") and any(
                summary[k].get(m, 0)
                for k in ("free", "likelihood")
                for m in ("global", "direction", "opposite")
            ):
                raise ValueError(
                    "Text-only or constant acoustic input distinguished identical words"
                )
            if (
                arm in [*PLAN["measure"]["prior_arms"], "contour"]
                and summary != prior["speakers"][speaker][arm]
            ):
                raise ValueError("Original translation scores did not reproduce")
            readers[speaker][arm] = summary
            pairs[arm].extend(decisions)
    pooled = {arm: baseline.combine([r[arm] for r in readers.values()]) for arm in files}
    effects = {}
    for key in PLAN["measure"]["required"] + PLAN["measure"]["secondary"]:
        a, b = key.split("_minus_")
        effects[key] = metrics.compare(pairs[a], pairs[b])
    if any(
        m["pairs"] != PLAN["data"]["held_pairs"] or m["rows"] != PLAN["data"]["held_rows"]
        for m in pooled.values()
    ) or any(e["predicates"] != PLAN["data"]["held_predicates"] for e in effects.values()):
        raise ValueError("Incomplete test panel")
    result = {
        "gate": gate(effects, pooled, readers),
        "speakers": readers,
        "pooled": pooled,
        "comparisons": effects,
        "locks": {k: ps.committed(data.receipt(k + "_predictions")) for k in PLAN["studies"]},
    }
    data.seal("test", result)
    print(result["gate"])
    for name, panel in pooled.items():
        print(
            name, panel["free"]["global"], panel["free"]["words_global"], panel["free"]["mean_chrf"]
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", nargs=2, metavar=("STUDY", "JOB"))
    mode.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.score:
        score()
    else:
        study, job = args.freeze
        record = verified(study, job, data.inputs())
        data.seal(study + "_predictions", record)
        print(study, job, len(record["outputs"]))
