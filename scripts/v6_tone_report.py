import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from scripts import run_v6_tone as job
from scripts import v6_tone_metrics as metrics
from scripts.v6_nv_hold import write_once

worker, data, CFG = job.worker, job.data, job.CFG
TRACKED = (
    Path("scripts/v6_tone_report.py"),
    Path("scripts/v6_tone_metrics.py"),
    Path("scripts/v6_quartet_contrasts.py"),
    Path("scripts/v6_reply_data.py"),
    Path("scripts/v6_translate_metrics.py"),
    data.INPUTS,
    job.PLAN,
)


def panel(pack, targets, arm, stops, vocab):
    if set(pack) != {"token_logp", "generated"} or arm not in worker.OUTPUTS:
        raise ValueError("Unexpected prediction fields")
    x, g = pack["token_logp"], pack["generated"]
    if (
        targets.ndim != 3
        or targets.shape[1] != 4
        or g.shape != targets.shape
        or g.dtype != np.int64
        or x.dtype != np.float32
        or x.shape != (len(targets), 4, 4, targets.shape[-1])
        or not np.isfinite(x).all()
        or x.max() > 1e-5
        or ((targets[:, None] < 0) & (x != 0)).any()
        or g.min() < -1
        or g.max() >= vocab
    ):
        raise ValueError("Malformed prediction tensor")
    metrics._lengths(g, stops)
    if arm == "zero":
        if (x != x[:, :1]).any() or (g != g[:, :1]).any():
            raise ValueError("The bypass depends on the code")
        g = g[:, :1]
    return int(np.count_nonzero(g >= 0))


def canonical(logp, targets, order):
    scores = {
        arm: data.restore(panel.transpose(0, 2, 1, 3), order).transpose(0, 2, 1, 3)
        for arm, panel in logp.items()
    }
    return scores, data.restore(targets, order)


def checkpoint(path, record, arm, initial, n):
    conf = CFG["training"]
    w = 0 if arm == "diagonal" else conf["weight"]
    state = torch.load(path, map_location="cpu", weights_only=True)
    layer = worker.restore(state, arm, CFG["intervention"], "cpu")
    expected = math.ceil(n / conf["micro_groups"]) * conf["epochs"]
    if (
        record["initial"] != initial
        or record["initial"] == record["final"]
        or worker.audit.model_hash(layer) != record["final"]
        or record["replay"] is not True
        or len(record["loss"]) != conf["epochs"]
        or record["weight"] != w
        or record["steps"] != expected
        or record["seen"] != n * conf["epochs"]
        or not all(math.isfinite(v) for v in record["loss"])
        or not 0 < record["peak_grad"] < math.inf
        or not 0 < record["seconds"] <= job.TIMEOUT
    ):
        raise ValueError("Training record mismatch")


def cache_check(stats, tokens, queries, cap):
    readout = CFG["intervention"]
    size = (2 * (readout["width"] + readout["size"]) + 20) * tokens + 32 * cap * queries
    if (
        stats["tokens"] != tokens
        or stats["queries"] != queries
        or stats["cache_bytes"] != size
        or not 0 < stats["seconds"] <= job.TIMEOUT
        or not 0 <= stats["max_error"] <= CFG["checks"]["subset_normalization_max_abs"]
    ):
        raise ValueError("Cache dimensions, counts or identity changed")


def readout(folder, record, src):
    plan, manifest = job.remote_fields(src)
    cfg = worker.settings(plan, manifest)
    original, _, train, dev = worker.compile_inputs(job.ROOT, manifest, cfg)
    initial = worker.audit.model_hash(worker.restore(original, "context", cfg, "cpu"))
    model_states = set()
    for name, batch in (("train", train), ("dev", dev)):
        packed = batch["targets"]
        cache_check(record["batches"][name], int((packed >= 0).sum()), len(packed), src["cap"])
    for arm in worker.ARMS:
        stats = record["training"][arm]
        checkpoint(folder / (arm + ".pt"), stats, arm, initial, len(train["prompts"]))
        model_states.add(stats["final"])
    if set(record["training"]) != set(worker.ARMS) or len(model_states) != len(worker.ARMS):
        raise ValueError("Duplicate or missing readout")
    targets = dev["targets"].numpy()
    tokens = 0
    logp = {}
    generated = {}
    for arm in worker.OUTPUTS:
        filename = arm + ".npz"
        subset = worker.qa.verified(folder / filename, record["outputs"][filename])
        tokens += panel(subset, targets, arm, src["stops"], cfg["vocab"])
        logp[arm] = subset["token_logp"]
        generated[arm] = subset["generated"]
    proof(record, tokens)
    return targets, logp, generated


def proof(record, tokens):
    smoke = record["smoke"]
    fidelity = record["fidelity"]
    if (
        not 0 <= smoke["end"] < smoke["start"] < math.inf
        or smoke["reset"] is not True
        or smoke["steps"] != CFG["training"]["smoke_steps"]
        or fidelity["first_token_match"] is not True
        or not all(
            0 <= fidelity[k] <= CFG["checks"]["prefix_hidden_relative_l2"]
            for k in ("incremental", "suffix")
        )
        or record["tokens"] != tokens
        or not all(
            0 < t < record["seconds"]
            for t in (
                smoke["seconds"],
                record["teacher_seconds"],
                record["generation_seconds"],
                record["reload_seconds"],
            )
        )
        or tokens / record["generation_seconds"] != record["tokens_per_second"]
    ):
        raise ValueError("Incomplete independent checks")


def checked(run):
    src = data.frozen()
    record = job.outputs(run)
    tensors = readout(job.folder(run), record, src)
    seal = {
        "study": job.STUDY,
        "job": run,
        "scope": CFG["scope"],
        "attribution": src["attribution"],
        "files": {str(path): job.ps.committed(path) for path in TRACKED},
        "cap": src["cap"],
        "arms": list(worker.OUTPUTS),
        "reply_grid": [len(tensors[0]), 4, 4],
        "clusters": src["clusters"],
        "training_receipt": record,
    }
    return seal, tensors


def freeze(run):
    if job.PRED.exists() or job.RESULT.exists():
        raise FileExistsError("Validation already recorded")
    seal, _ = checked(run)
    write_once(job.PRED, seal)
    print("sealed", run, seal["reply_grid"], seal["clusters"])


def alignment(tensors):
    targets, logp, generated = tensors
    meta = data.frozen()
    local = worker.qa.verified(data.path("local"), meta["files"]["local"]["sha"])
    if (
        set(local) != {"order", "components"}
        or local["components"].shape != (len(targets),)
        or len(np.unique(local["components"])) != meta["clusters"]["dev"]
    ):
        raise ValueError("Unexpected local keys")
    fixed, replies = canonical(logp, targets, local["order"])
    return fixed, generated, replies, local["components"], meta["stops"]


def score():
    if not job.PRED.is_file():
        raise FileNotFoundError(job.PRED)
    digest = job.ps.committed(job.PRED)
    sealed = json.loads(job.PRED.read_bytes())
    rebuilt, tensors = checked(sealed["job"])
    if rebuilt != sealed:
        raise ValueError("Scoring requires the frozen prediction digest")
    logp, generated, targets, components, stops = alignment(tensors)
    from scripts import v6_reply_data as language

    render, _, markers = language.tokenizer()
    vocab = render.args[0]
    if list(markers) != stops or language.qd.vocabulary_pins() != data.frozen()["tokenizer"]:
        raise ValueError("Tokenizer or stop tokens changed")

    def decode(seq):
        return vocab.decode(seq, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    results = metrics.evaluate(
        logp, generated, targets, components, stops, decode, CFG["evaluation"]
    )
    return {
        "predictions": digest,
        "scope": CFG["scope"],
        "attribution": CFG["attribution"],
        "unit": CFG["evaluation"]["unit"],
        "source_partition": CFG["inputs"]["partition"],
        "labels": CFG["labels"],
        **results,
    }


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze")
    group.add_argument("--score", action="store_true")
    group.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.freeze:
        freeze(args.freeze)
        return
    result = score()
    if args.score:
        write_once(job.RESULT, result)
    else:
        job.ps.committed(job.RESULT)
        if json.loads(job.RESULT.read_bytes()) != result:
            raise ValueError("Validation replay changed")
    print(
        "verified" if args.verify else "scored",
        result["metrics"]["queries"],
        result["gate"]["passed"],
    )


if __name__ == "__main__":
    main()
