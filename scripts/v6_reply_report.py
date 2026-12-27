import argparse

import numpy as np

from scripts import run_v6_reply as runner
from scripts import v6_prosem as ps
from scripts import v6_prosem_audio as audio
from scripts import v6_prosem_qwen_data as qd
from scripts import v6_reply_corpus as corpus
from scripts import v6_reply_data as inputs
from scripts import v6_reply_metrics as metrics
from scripts.v6_translate_report import invariant, translations

PLAN = corpus.PLAN
LIMITS = PLAN["training"]
PAD = PLAN["frozen"]["pad"]


def cost(matrix, beta, nll_weight):
    if (
        matrix.ndim != 2
        or not matrix.size
        or matrix.shape[1] % 4
        or beta <= 0
        or nll_weight < 0
        or not np.isfinite(matrix).all()
        or np.any(matrix > 0)
    ):
        raise ValueError("Invalid development matrix")
    correct, foil = matrix[:, ::2].astype(float), matrix[:, 1::2].astype(float)
    return (np.logaddexp(0.0, beta * (foil - correct)) / beta - nll_weight * correct).mean(1)


def validate(data, n, choices, pad, stops, limit):
    if set(data) != {"logp", "lengths", "generated"}:
        raise ValueError("Unexpected reply fields")
    logp, lengths, ids = data["logp"], data["lengths"], data["generated"]
    if (
        logp.shape != (n, choices)
        or logp.dtype.kind != "f"
        or not np.isfinite(logp).all()
        or np.any(logp > 0)
        or lengths.shape != (n,)
        or lengths.dtype.kind not in "iu"
        or np.any(lengths <= 0)
        or np.any(lengths > limit)
        or ids.shape != (n, limit)
        or ids.dtype.kind not in "iu"
        or np.any(ids < 0)
        or np.any(ids >= 248320)
    ):
        raise ValueError("Invalid reply probability or sequence")
    stop = np.isin(ids, stops)
    position = np.arange(limit)[None]
    if (
        np.any(stop & (position < lengths[:, None] - 1))
        or np.any((lengths < limit) & ~stop[np.arange(n), lengths - 1])
        or np.any((position >= lengths[:, None]) & (ids != pad))
    ):
        raise ValueError("Unaccounted stop or missing padding")


def language(record, key):
    item = record["inputs"]["test"]["data"][key]
    return audio.load(corpus.ROOT / "inputs" / item["file"], item["sha"])


def verify_fit(path, info, arm):
    values = np.load(path, allow_pickle=False)
    valid = cost(values, LIMITS["beta"], LIMITS["nll_weight"])
    epochs = LIMITS["epochs"]
    swaps = info["swaps"]
    if (
        values.dtype.kind != "f"
        or values.shape != (epochs, PLAN["cohort"]["val"]["pairs"] * 4)
        or len(info["training"]) != epochs
        or not np.isfinite(info["training"]).all()
        or info["epoch"] != int(np.argmin(valid)) + 1
        or len(info["validation"]) != epochs
        or not np.allclose(info["validation"], valid, atol=1e-7, rtol=0)
        or info["parameters"] <= 0
        or not 0 <= info["replay_error"] <= 0.005
        or len(swaps) != epochs
        or (
            not all(0 < n < PLAN["cohort"]["train"]["pairs"] for n in swaps)
            if PLAN["arms"][arm][1] == "randomized"
            else any(swaps)
        )
    ):
        raise ValueError("Epoch selection, swap or checkpoint replay failed")


def checked(study, job, stamp):
    record = runner.outputs(study, job, stamp)
    folder = runner.result(study, job)
    fields = language(stamp, "language")
    if set(fields) != {"audio", "text", "fixed_audio", "candidates"}:
        raise ValueError("Held inputs must exclude reply targets and label mappings")
    arms = PLAN["studies"][study]
    smoke = record["wiring"]
    if (
        set(record["arms"]) != set(arms)
        or smoke["arm"] != arms[0]
        or not 0 <= smoke["final"] < smoke["initial"]
    ):
        raise ValueError("Incomplete development or failed training rehearsal")
    expected = set()
    for key in arms + PLAN["controls"][study]:
        name = key + ".npz"
        expected.add(name)
        data = audio.load(folder / name, record["outputs"][name])
        validate(
            data,
            PLAN["cohort"]["test"]["clips"],
            len(PLAN["labels"]),
            PAD,
            stamp["stops"],
            PLAN["decoding"]["max_new_tokens"],
        )
        if key in arms:
            expected.update((key + ".pt", key + "_dev.npy"))
            verify_fit(folder / (key + "_dev.npy"), record["arms"][key], key)
        elif key != "init":
            kind = "text" if key == "text" else "audio"
            groups = np.unique(fields[kind], axis=0, return_inverse=True)[1].reshape(-1)
            invariant(data, groups)
    if expected != set(record["outputs"]):
        raise ValueError("Incomplete or unexpected files")
    return record


def verified_locks():
    stamp = corpus.read("inputs")
    records = {study: corpus.read(study + "_predictions") for study in PLAN["studies"]}
    for study, record in records.items():
        actual = checked(study, record["job"], stamp)
        if record != actual | {"design": stamp["design"]}:
            raise ValueError("Reply predictions changed after the lock")
    return stamp, records


def held_panel(stamp):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(qd.TOKENIZER, local_files_only=True)
    panel = corpus.panels()["test"]
    if (
        stamp["inputs"]["test"]["order"] != corpus.fingerprint(panel)
        or stamp["folds"] != ps.digest(corpus.META)
        or stamp["tokenizer"] != qd.vocabulary_pins()
    ):
        raise ValueError("Changed actor or scenario mapping")
    slots = language(stamp, "small")["small"]
    durations = slots[:, :, -3]
    levels = (slots[:, :, -2] * durations).sum(1) / durations.sum(1)
    counts = (durations > 0).sum(1)
    render, encode, stops = inputs.tokenizer()
    source = inputs.language(panel, counts, render, encode, stops[0], held=True)
    table = language(stamp, "language")
    if stops != stamp["stops"] or any(not np.array_equal(table[k], x) for k, x in source.items()):
        raise ValueError("Held prompt or candidate order changed")
    return tokenizer, panel, counts, levels


def score():
    stamp, records = verified_locks()
    tokenizer, panel, counts, levels = held_panel(stamp)
    outputs = {}
    for study, record in records.items():
        for key in PLAN["studies"][study] + PLAN["controls"][study]:
            name = key + ".npz"
            outputs[key] = audio.load(
                runner.result(study, record["job"]) / name, record["outputs"][name]
            )
    results = {}
    for key, output in outputs.items():
        texts, limits = translations(output, tokenizer.decode, stamp["stops"])
        result = metrics.grade(
            panel, texts, output["logp"], outputs["text"]["logp"], counts, levels
        )
        result["unique"]["at_limit"] = sum(limits)
        results[key] = result
    for collection in ("primary", "expressive"):
        if any(
            row["both"] or row["free"] or row["direction"] or not row["same"]
            for row in results["text"][collection]
        ):
            raise ValueError("Same-context text control differentiated identical prompts")
    aggregate = {k: metrics.aggregate(v) for k, v in results.items()}
    effects = metrics.contrasts(results)
    gate = metrics.gate(effects, aggregate)
    corpus.seal(
        "test",
        {
            "locks": {s: ps.committed(corpus.receipt(s + "_predictions")) for s in records},
            "arms": aggregate,
            "comparisons": effects,
            "gate": gate,
        },
    )
    for key, block in aggregate.items():
        a, b = block["primary"], block["expressive"]
        print(key, a["both"], a["hits"], a["direction"], a["free"], b["both"], b["free"])
    print(gate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze", nargs=2, metavar=("STUDY", "JOB"))
    group.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.score:
        score()
    else:
        study, job = args.freeze
        record = checked(study, job, corpus.read("inputs"))
        corpus.seal(study + "_predictions", record)
        print("sealed", study, job, len(record["outputs"]))
