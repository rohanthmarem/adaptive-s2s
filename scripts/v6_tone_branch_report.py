import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from scripts import v6_tone_branch_metrics as metrics
from scripts import v6_tone_data as data

ARMS = metrics.ARMS
DESIGN = data.PLAN.with_name("tone_branch_plan.json")
PRED = DESIGN.with_name("tone_branch_predictions.json")
RESULT = DESIGN.with_name("tone_branch_validation.json")
TRACKED = (
    DESIGN,
    data.INPUTS,
    data.PLAN,
    Path("scripts/v6_tone_branch_report.py"),
    Path("scripts/v6_tone_branch_metrics.py"),
    Path("scripts/v6_tone_branch_replay.py"),
    Path("scripts/v6_tone_metrics.py"),
    Path("scripts/v6_quartet_contrasts.py"),
    Path("scripts/v6_translate_metrics.py"),
    Path("scripts/v6_reply_data.py"),
    Path("scripts/v6_tone_branch_data.py"),
    Path("scripts/v6_tone_branch_fit.py"),
    Path("scripts/run_v6_tone_branch.py"),
    Path("scripts/v6_tone_branch_gpu.py"),
)


def digest(path):
    from scripts.v6_prosem import committed

    return committed(path)


def restore_columns(targets, teacher, generated, keys):
    if (
        set(keys) != {"components", "order"}
        or keys["components"].shape != (73,)
        or keys["components"].dtype != np.int64
        or len(np.unique(keys["components"])) != 59
        or set(teacher) != set(ARMS)
        or set(generated) != set(ARMS)
        or targets.shape[:2] != (73, 4)
        or any(a.shape != (73, 4, 4) for a in teacher.values())
        or any(a.shape != targets.shape for a in generated.values())
    ):
        raise ValueError("Incomplete development key or predictions")
    scores = {
        name: data.restore(row.transpose(0, 2, 1), keys["order"]).transpose(0, 2, 1).copy()
        for name, row in teacher.items()
    }
    return scores, generated, data.restore(targets, keys["order"]), keys["components"]


def changes(paths):
    output = {}
    for arm in ARMS[1:]:
        difference = paths[arm] != paths["context"]
        changed = difference.any(axis=2)
        first = np.argmax(difference, axis=2)[changed]
        output[arm] = {
            "changed": int(changed.sum()),
            "queries": int(changed.any(axis=1).sum()),
            "first": dict(Counter(map(str, first.tolist()))),
        }
    return output


def checked(tag):
    from scripts import run_v6_tone_branch as job
    from scripts import v6_tone_branch_gpu as worker
    from scripts import v6_tone_branch_replay as numeric

    source = data.frozen()
    archive = job.outputs(tag)
    fitted = json.loads(job.FIT.read_bytes())
    states = job.controllers(fitted)
    directory = job.learner.folder(job.CFG["training_job"]) / "fit"
    models = {
        a: worker.restore(directory / (a + ".pt"), state, "cpu") for a, state in states.items()
    }
    parent = json.loads(job.learner.PRED.read_bytes())["training_receipt"]
    read = worker.parent.qa.verified
    dev = read(data.path("dev"), source["files"]["dev"]["sha"])
    prior = read(job.learner.PARENT / "context.npz", parent["outputs"]["context.npz"])
    teacher = read(job.folder(tag) / "teacher.npz", archive["outputs"]["teacher.npz"])
    paths = read(job.folder(tag) / "paths.npz", archive["outputs"]["paths.npz"])
    report = numeric.replay(teacher, paths, prior, dev["targets"], models, source["stops"])
    scores = {k: teacher[k] for k in ARMS}
    generated = {k: paths[k] for k in ARMS}
    seal = {
        "study": job.STUDY,
        "job": tag,
        "collection": fitted["collection"],
        "files": {str(p): digest(p) for p in (*TRACKED, job.FIT, job.PLAN, job.learner.PRED)},
        "worker": archive,
        "cap": source["cap"],
        "reference": parent["outputs"]["context.npz"],
        "checks": report,
        "generation": changes(generated),
        "arms": list(ARMS),
        "components": source["clusters"]["dev"],
        "scope": "reused_development",
        "promote": False,
    }
    json.dumps(seal, allow_nan=False)
    return seal, (dev["targets"], scores, generated)


def freeze(tag):
    if PRED.exists() or RESULT.exists() or PRED.is_symlink() or RESULT.is_symlink():
        raise FileExistsError("Development already captured")
    seal, _ = checked(tag)
    with PRED.open("x") as f:
        json.dump(seal, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    print("frozen", tag)


def alignment(tensors):
    from scripts import v6_prosem_qwen_gpu as qa
    from scripts import v6_reply_data as language

    meta = data.frozen()
    local = qa.verified(data.path("local"), meta["files"]["local"]["sha"])
    fixed = restore_columns(*tensors, local)
    render, _, markers = language.tokenizer()
    vocab = render.args[0]
    if list(markers) != meta["stops"] or language.qd.vocabulary_pins() != meta["tokenizer"]:
        raise ValueError("Tokenizer registration drift")

    def decode(tokens):
        return vocab.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    return metrics.evaluate(*fixed, meta["stops"], decode, json.loads(DESIGN.read_bytes()))


def score():
    if not PRED.is_file():
        raise FileNotFoundError(PRED)
    sha = digest(PRED)
    observed = json.loads(PRED.read_bytes())
    rebuilt, tensors = checked(observed["job"])
    if observed != rebuilt:
        raise ValueError("Locked prediction mismatch")
    result = alignment(tensors)
    return {
        "predictions": sha,
        "scope": observed["scope"],
        "generation": observed["generation"],
        "attribution": data.frozen()["attribution"],
        "labels": data.CFG["labels"],
        **result,
    }


def main():
    import torch

    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--freeze")
    action.add_argument("--score", action="store_true")
    action.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.freeze:
        freeze(args.freeze)
        return
    result = score()
    if args.score:
        from scripts.v6_nv_hold import write_once

        write_once(RESULT, result)
    else:
        digest(RESULT)
        if json.loads(RESULT.read_bytes()) != result:
            raise ValueError("Development replay changed")
    print(
        "verified" if args.verify else "scored",
        result["metrics"]["queries"],
        result["gate"]["passed"],
    )


if __name__ == "__main__":
    main()
