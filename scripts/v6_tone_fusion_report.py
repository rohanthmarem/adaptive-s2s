import argparse
import json
import math
from pathlib import Path

import numpy as np

from scripts import run_v6_tone_fusion as job

ARTIFACTS = {arm + ".npz" for arm in job.OUTPUTS}
RESULT = job.PLAN.with_name("tone_fusion_validation.json")
SOURCES = [
    Path("scripts") / name
    for name in (
        "v6_tone_fusion_report.py",
        "v6_tone_fusion_metrics.py",
        "v6_tone_attention_metrics.py",
        "v6_tone_attention_report.py",
        "v6_tone_metrics.py",
        "v6_quartet_contrasts.py",
        "v6_reply_data.py",
        "v6_translate_metrics.py",
        "v6_tone_report.py",
    )
]


def proof(data, run, head, source, tokens):
    measured = data["validation"]
    times = measured["times"]
    if (
        data["job"] != run
        or data["study"] != job.STUDY
        or data["hardware"] != head["hardware"]
        or data["source"] != source
        or data["plan"] != head["design"]
        or data["model_sha"] != job.MODEL
        or data["unchanged"] is not True
        or data["transformers"] != job.VERSION
        or "T4" not in data["device"]
        or not data["torch"]
        or type(data["peak_bytes"]) is not int
        or not 0 < data["peak_bytes"] <= 16 * 2**30
        or set(data["outputs"]) != ARTIFACTS
        or measured["tokens"] != tokens
        or measured["replay"] is not True
        or set(times) != {"token_logp", "generated"}
        or not all(type(t) in (int, float) and 0 < t < math.inf for t in times.values())
        or not math.fsum(times.values()) <= data["seconds"] <= job.TIMEOUT
    ):
        raise ValueError("Inconsistent frozen inference receipt")


def drift(targets, logp, generated, prior, support, stops):
    expected, prior_lp, prior_ids = prior
    if not np.array_equal(targets, expected) or np.isin(stops, support).any():
        raise ValueError("Changed labels or invalid stop support")
    off = (targets >= 0) & ~np.isin(targets, support)
    mask = np.broadcast_to(off[:, None], logp["p40"].shape)
    for name in ("fusion", "shifted"):
        if not np.array_equal(logp[name][mask], logp["p40"][mask]):
            raise ValueError("Corrections moved off-support teacher probabilities")
    old = prior_ids["context"]
    new = generated["p40"]
    if old.shape != new.shape or prior_lp["context"].shape != mask.shape:
        raise ValueError("Invalid replay geometry")
    changed = (old != new).any(-1)
    diff = np.abs(logp["p40"] - prior_lp["context"])
    return {
        "fixed_stop_tokens": int(np.isin(targets, stops).sum()) * mask.shape[1],
        "off_support_tokens": int(mask.sum()),
        "replies": int(changed.size),
        "changed_replies": int(changed.sum()),
        "changed_by_cue": changed.sum(0).tolist(),
        "changed_at_first": int((old[..., 0] != new[..., 0]).sum()),
        "changed_positions_including_padding": int((old != new).sum()),
        "teacher_max_abs": float(diff.max()),
        "teacher_max_by_cue": diff.max((0, 2, 3)).tolist(),
    }


def checked(run):
    from scripts import v6_tone_attention_report as old
    from scripts import v6_tone_report as baseline
    from scripts.v6_prosem import committed, digest

    folder = job.folder(run)
    if (
        folder.is_symlink()
        or {p.name for p in folder.iterdir()} != ARTIFACTS | {"source.json", "complete.json"}
        or any(p.is_symlink() or not p.is_file() for p in folder.iterdir())
    ):
        raise ValueError("Unexpected evaluation artifacts")
    files, head = job.signature()
    if json.loads((folder / "source.json").read_bytes()) != head:
        raise ValueError("Changed evaluation provenance")
    data = json.loads((folder / "complete.json").read_bytes())
    if data["outputs"] != {name: digest(folder / name) for name in ARTIFACTS}:
        raise ValueError("Changed model outputs")
    ref = json.loads(old.job.PRED.read_bytes())
    replay, prior = old.checked(ref["job"])
    if ref != replay:
        raise ValueError("Prior attention checkpoint failed to replay")
    numeric = baseline.worker.qa.verified
    targets = numeric(files["dev_tone.npz"], head["files"]["dev_tone.npz"])["targets"]
    support = numeric(files["initial_tone.npz"], head["files"]["initial_tone.npz"])["support"]
    plan = json.loads(job.PLAN.read_bytes())
    cfg = plan["inputs"]
    scores, replies = {}, {}
    tokens = 0
    for name in job.OUTPUTS:
        filename = name + ".npz"
        pack = numeric(folder / filename, data["outputs"][filename])
        tokens += baseline.panel(pack, targets, "context", cfg["stops"], cfg["vocab"])
        scores[name] = pack["token_logp"]
        replies[name] = pack["generated"]
    proof(data, run, head, digest(folder / "source.json"), tokens)
    audit = drift(targets, scores, replies, prior, support, cfg["stops"])
    if audit["fixed_stop_tokens"] != cfg["queries"] * 16 or audit["replies"] != cfg["queries"] * 4:
        raise ValueError("Incomplete panel")
    seal = {
        "job": run,
        "source": {str(p): committed(p) for p in SOURCES},
        "baseline": committed(old.job.PRED),
        "plan": committed(job.PLAN),
        "scope": plan["scope"],
        "attribution": plan["attribution"],
        "worker": data,
        "audit": audit,
    }
    return seal, (targets, scores, replies)


def score():
    from scripts import v6_reply_data as language
    from scripts import v6_tone_fusion_metrics as metrics
    from scripts import v6_tone_report as baseline
    from scripts.v6_prosem import committed

    link = committed(job.PRED)
    sealed = json.loads(job.PRED.read_bytes())
    replay, raw = checked(sealed["job"])
    if replay != sealed:
        raise ValueError("Expected locked predictions")
    logp, generated, targets, groups, stops = baseline.alignment(raw)
    render, _, markers = language.tokenizer()
    if (
        list(markers) != stops
        or language.qd.vocabulary_pins() != baseline.data.frozen()["tokenizer"]
    ):
        raise ValueError("Invalid development tokenizer")

    def decode(seq):
        return render.args[0].decode(
            seq, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )

    plan = json.loads(job.PLAN.read_bytes())
    result = metrics.evaluate(
        logp, generated, targets, groups, stops, decode, labels=plan["inputs"]["labels"]
    )
    return {
        "predictions": link,
        "scope": sealed["scope"],
        "attribution": sealed["attribution"],
        "audit": sealed["audit"],
        **result,
    }


def main():
    import torch

    from scripts.v6_nv_hold import write_once
    from scripts.v6_prosem import committed

    parser = argparse.ArgumentParser()
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--freeze")
    g.add_argument("--score", action="store_true")
    g.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.freeze:
        if RESULT.exists() or job.PRED.exists():
            raise FileExistsError("Fusion scores already frozen")
        seal, _ = checked(args.freeze)
        write_once(job.PRED, seal)
        print("sealed", args.freeze, seal["audit"])
        return
    result = score()
    if args.score:
        write_once(RESULT, result)
    else:
        committed(RESULT)
        if json.loads(RESULT.read_bytes()) != result:
            raise ValueError("Development replay changed")
    print(
        "verified" if args.verify else "scored",
        result["gate"]["passed"],
        result["metrics"]["pairs"],
    )


if __name__ == "__main__":
    main()
