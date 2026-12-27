import argparse
from collections import defaultdict

import numpy as np

from scripts import run_v6_translate as runner
from scripts import v6_prosem as ps
from scripts import v6_prosem_audio as audio
from scripts import v6_prosem_qwen_data as qd
from scripts import v6_translate_corpus as cut
from scripts import v6_translate_metrics as metrics


PLAN = cut.PLAN
TRAIN = PLAN["training"]
PAD = PLAN["frozen"]["pad"]


def choose(valid, rows):
    if (
        valid.shape != (TRAIN["epochs"], rows) or not np.isfinite(valid).all()
        or np.any(valid < 0)
    ):
        raise ValueError("Invalid validation panel")
    means = valid.mean(1, dtype=np.float64)
    return int(means.argmin()) + 1, float(means.min())


def validate(data, count, pad, stops, limit):
    n = len(count)
    if set(data) != {"logp", "lengths", "generated"}:
        raise ValueError("Unknown translation output")
    scores, lengths, ids = data["logp"], data["lengths"], data["generated"]
    if (
        scores.shape != (n, 4) or not np.isfinite(scores).all()
        or np.any(scores > 0) or np.any(scores[np.arange(4)[None] >= count[:, None]] != 0)
        or lengths.shape != (n,) or lengths.dtype.kind not in "iu"
        or not np.all((0 < lengths) & (lengths <= limit))
        or ids.shape != (n, limit) or ids.dtype.kind not in "iu" or np.any(ids < 0)
    ):
        raise ValueError("Malformed generated tokens or log likelihoods")
    actual_stop = np.isin(ids, stops)
    positions = np.arange(limit)[None]
    if (
        np.any(actual_stop & (positions < lengths[:, None] - 1))
        or np.any((lengths < limit) & ~actual_stop[np.arange(n), lengths - 1])
        or np.any((positions >= lengths[:, None]) & (ids != pad))
    ):
        raise ValueError("Generation stopped early or continued beyond a stop")


def invariant(data, groups):
    _, first, inverse = np.unique(groups, return_index=True, return_inverse=True)
    for values in data.values():
        if not np.array_equal(values, values[first[inverse.reshape(-1)]]):
            raise ValueError("A control saw recording-specific information")


def translations(arrays, decode, stops):
    texts, limited = [], []
    for ids, n in zip(arrays["generated"], arrays["lengths"], strict=True):
        at_cap = int(ids[n - 1]) not in stops
        limited.append(at_cap)
        texts.append(decode(ids[:int(n) - int(not at_cap)].tolist()))
    return texts, limited


def controls(study):
    return PLAN["controls"]["bytes"] if study == "bytes" else []


def input_table(stamp, speaker, study):
    spec = stamp["inputs"][study][speaker]["test"]
    keys = ("group", "candidates")
    chunks = {k: [] for k in keys}
    for item in spec["shards"]:
        arrays = audio.load(cut.ROOT / item["name"], item["sha"])
        for k in keys:
            chunks[k].append(arrays[k])
    group, choices = [np.concatenate(chunks[k]) for k in keys]
    if len(group) != ps.DATA["splits"]["test"]["rows"]:
        raise ValueError("Invalid test row count")
    return group, choices


def checked(study, job, stamp):
    receipt = runner.outputs(study, job, stamp)
    directory = runner.result(study, job)
    summaries, outputs = {}, set()
    for speaker in ps.SPEAKERS:
        source = ps.other(speaker)
        group, options = input_table(stamp, speaker, study)
        count = (options[:, :, 0] != PAD).sum(1)
        for arm in PLAN["studies"][study] + controls(study):
            key = f"{source}_{arm}"
            name = key + ".npz"
            outputs.add(name)
            data = audio.load(directory / name, receipt["outputs"][name])
            if arm in controls(study):
                invariant(data, group)
            else:
                outputs.add(key + ".pt")
                info = receipt["studies"][key]
                selection = choose(data.pop("validation"), ps.DATA["splits"]["dev"]["rows"])
                if (
                    selection != (info["epoch"], info["validation"])
                    or (info["source"], info["target"], info["arm"]) != (source, speaker, arm)
                    or len(info["loss"]) != TRAIN["epochs"] or not np.isfinite(info["loss"]).all()
                    or info["parameters"] <= 0
                ):
                    raise ValueError("Inconsistent selection of acoustic bridge")
                summaries[key] = info
            validate(data, count, PAD, stamp["stops"], PLAN["decoding"]["max_new_tokens"])
            for a in range(3):
                for b in range(a + 1, 4):
                    rows = np.all(options[:, a] == options[:, b], axis=1)
                    if np.any(data["logp"][rows, a] != data["logp"][rows, b]):
                        raise ValueError("Identical references should tie")
    if outputs != set(receipt["outputs"]) or set(summaries) != set(receipt["studies"]):
        raise ValueError("Incomplete or unexpected training artifacts")
    return receipt


def combine(blocks):
    totals = {key: sum(b[key] for b in blocks) for key in ("rows", "pairs", "phrases")}
    for kind in ("free", "likelihood"):
        totals[kind] = {}
        keys = set().union(*(b[kind] for b in blocks))
        for key in keys - {"shared_recall", "mean_chrf"}:
            totals[kind][key] = sum(b[kind].get(key, 0) for b in blocks)
    free = totals["free"]
    free["shared_recall"] = (
        sum(b["free"]["shared_rows"] * (b["free"]["shared_recall"] or 0) for b in blocks)
        / free["shared_rows"] if free["shared_rows"] else None
    )
    free["mean_chrf"] = sum(b["rows"] * b["free"]["mean_chrf"] for b in blocks) / totals["rows"]
    return totals

def score():
    stamp = cut.sealed("inputs")
    locked = {study: cut.sealed(study + "_predictions") for study in PLAN["studies"]}
    for study, record in locked.items():
        receipt = checked(study, record["job"], stamp)
        if record != receipt:
            raise ValueError("Remote training artifacts changed after the prediction lock")

    from transformers import AutoTokenizer

    if stamp["tokenizer"] != qd.vocabulary_pins():
        raise ValueError("Scoring tokenizer changed")
    tokenizer = AutoTokenizer.from_pretrained(qd.TOKENIZER, local_files_only=True)
    split = ps.partition(ps.workbook())
    audio_record = ps.read("audio")
    results = {}
    paired = defaultdict(list)
    for speaker in ps.SPEAKERS:
        rows = cut.ordered(split, speaker, "test", audio_record)
        answers = cut.options(rows)
        details = {}
        for study, record in locked.items():
            group, table = input_table(stamp, speaker, study)
            if not np.array_equal(group, np.unique([r.text for r in rows], return_inverse=True)[1]):
                raise ValueError("Test case order changed")
            for choices, ids in zip(answers, table, strict=True):
                given = tuple(tokenizer.decode(c[c != PAD].tolist()) for c in ids if c[0] != PAD)
                if choices != given:
                    raise ValueError("Wrong candidate translations")
            folder = runner.result(study, record["job"])
            for arm in PLAN["studies"][study] + controls(study):
                name = f"{ps.other(speaker)}_{arm}.npz"
                data = audio.load(folder / name, record["outputs"][name])
                texts, limits = translations(data, tokenizer.decode, stamp["stops"])
                measures, decisions = metrics.grade(rows, texts, data["logp"], limits)
                if arm in controls(study) and any(
                    measures[key][metric] for key in ("free", "likelihood")
                    for metric in ("global", "opposite", "direction")
                ):
                    raise ValueError("Constant control distinguished identical scripts")
                measures["free"]["special"] = int(np.isin(
                    data["generated"],
                    list(set(tokenizer.all_special_ids) - set(stamp["stops"]) - {PAD}),
                ).any(1).sum())
                details[arm] = measures
                paired[arm].extend(decisions)
        results[speaker] = details
    combined = {key: combine([s[key] for s in results.values()]) for key in paired}
    if any(
        m["pairs"] != PLAN["data"]["held_pairs"] or m["rows"] != PLAN["data"]["held_rows"]
        for m in combined.values()
    ):
        raise ValueError("Missing translations")
    effects = {
        f"{left}_minus_{right}": metrics.compare(paired[left], paired[right])
        for left, right in (
            ("pq", "randomized"), ("wide", "continued"), ("pq", "contour"),
            ("pq", "small"), ("small", "contour"), ("wide", "small"), ("continued", "small"),
        )
    }
    if any(m["predicates"] != PLAN["data"]["held_predicates"] for m in effects.values()):
        raise ValueError("Missing held predicate")
    cut.commit_record("test", {
        "locks": {s: ps.committed(cut.receipt(s + "_predictions")) for s in locked},
        "speakers": results, "pooled": combined, "comparisons": effects,
    })
    for arm, item in combined.items():
        print(arm, item["free"]["global"], item["free"]["opposite"],
              round(item["free"]["mean_chrf"], 4), item["likelihood"]["global"])


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", nargs=2, metavar=("STUDY", "JOB"))
    mode.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.score:
        score()
    else:
        study, job = args.freeze
        record = checked(study, job, cut.sealed("inputs"))
        cut.commit_record(study + "_predictions", record)
        print("sealed", study, job, len(record["outputs"]))


if __name__ == "__main__":
    main()
