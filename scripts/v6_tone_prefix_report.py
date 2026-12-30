import argparse
import json
import math
from pathlib import Path

import numpy as np

from scripts import run_v6_tone_prefix as job
from scripts import v6_tone_fusion_report as prior

RESULT = job.PLAN.with_name("tone_prefix_validation.json")
SOURCES = [
    Path("scripts/v6_tone_prefix_report.py"),
    Path("tests/test_v6_tone_prefix_report.py"),
]
OPENING = 32


def replay(scores, ids, old_scores, old_ids):
    changes = {}
    for name in prior.job.OUTPUTS:
        control = name == "p40"
        boundary = ids[name].shape[-1] if control else OPENING
        if (
            scores[name].shape != old_scores[name].shape
            or ids[name].shape != old_ids[name].shape
            or not np.array_equal(
                scores[name][..., :boundary], old_scores[name][..., :boundary]
            )
            or not np.array_equal(
                scores[name][..., boundary:], old_scores["p40"][..., boundary:]
            )
            or not np.array_equal(
                ids[name][..., :boundary], old_ids[name][..., :boundary]
            )
        ):
            raise ValueError(f"Unexplained drift in {name}")
        changes[name] = int((ids[name] != old_ids[name]).any(-1).sum())
    return {
        "opening": OPENING,
        "prefix_exact": True,
        "control_exact": True,
        "changed_replies": changes,
    }


def additional(current, earlier):
    from scripts.v6_tone_fusion_metrics import _repetition

    now = current["diagnostics"]["arms"]["fusion"]
    before = earlier["diagnostics"]["arms"]["fusion"]
    checks = {
        "prior_protocol": current["gate"]["passed"],
        "fewer_repeats": _repetition(now) < _repetition(before),
        "more_endings": now["lexical_stop_count"] > before["lexical_stop_count"],
        **{
            "overlap_lower_above_" + key: current["metrics"]["overlap"]["paired"][key][
                "both"
            ]["low"]
            > 0
            for key in ("p40", "shifted")
        },
    }
    return {"checks": checks, "passed": all(checks.values())}


def checked(run):
    from scripts import v6_tone_report as base
    from scripts.v6_prosem import committed, digest

    folder = job.folder(run)
    if (
        folder.is_symlink()
        or {p.name for p in folder.iterdir()}
        != prior.ARTIFACTS | {"source.json", "complete.json"}
        or any(p.is_symlink() or not p.is_file() for p in folder.iterdir())
    ):
        raise ValueError("Unexpected prefix artifacts")
    _, head = job.signature()
    source = digest(folder / "source.json")
    if json.loads((folder / "source.json").read_bytes()) != head:
        raise ValueError("Altered source receipt")
    receipt = json.loads((folder / "complete.json").read_bytes())
    expected = {
        "job": run,
        "study": job.STUDY,
        "source": source,
        "plan": head["design"],
        "hardware": head["hardware"],
        "opening": OPENING,
        "model_sha": prior.job.MODEL,
        "transformers": prior.job.VERSION,
        "outputs": {k: digest(folder / k) for k in prior.ARTIFACTS},
    }
    proof = receipt["validation"]
    times = proof["times"]
    if (
        any(receipt[k] != v for k, v in expected.items())
        or receipt["unchanged"] is not True
        or not receipt["torch"]
        or "T4" not in receipt["device"]
        or type(receipt["peak_bytes"]) is not int
        or not 0 < receipt["peak_bytes"] <= 16 * 2**30
        or proof["replay"] is not True
        or set(times) != {"token_logp", "generated"}
        or not all(type(t) in (int, float) and 0 < t < math.inf for t in times.values())
        or not math.fsum(times.values()) <= receipt["seconds"] <= prior.job.TIMEOUT
    ):
        raise ValueError("Invalid prefix execution proof")
    reference = json.loads(prior.job.PRED.read_bytes())
    older, (targets, old_scores, old_ids) = prior.checked(reference["job"])
    if older != reference:
        raise ValueError("Invalid P42 reference")
    scores, ids, tokens = {}, {}, 0
    plan = json.loads(job.PLAN.read_bytes())
    cfg = plan["inputs"]
    for name in prior.job.OUTPUTS:
        entry = name + ".npz"
        pack = base.worker.qa.verified(folder / entry, receipt["outputs"][entry])
        tokens += base.panel(pack, targets, "context", cfg["stops"], cfg["vocab"])
        scores[name], ids[name] = pack["token_logp"], pack["generated"]
    if tokens != proof["tokens"]:
        raise ValueError("Unaccounted prefix emissions")
    seal = {
        "job": run,
        "source": {str(p): committed(p) for p in SOURCES},
        "baseline": committed(prior.job.PRED),
        "plan": committed(job.PLAN),
        "scope": plan["scope"],
        "attribution": plan["attribution"],
        "worker": receipt,
        "audit": replay(scores, ids, old_scores, old_ids),
    }
    return seal, (targets, scores, ids)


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
    previous = json.loads(prior.RESULT.read_bytes())
    return {
        "additional": additional(result, previous),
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
            raise FileExistsError("Prefix scores already frozen")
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
        result["additional"]["passed"],
        result["metrics"]["pairs"],
    )


if __name__ == "__main__":
    main()
