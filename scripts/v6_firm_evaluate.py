from pathlib import Path

import numpy as np
import torch

from scripts import v6_firm_metrics as metrics
from scripts import v6_firm_rank as rank
from scripts import v6_firm_reply as playback

data = playback.data
SCORE = data.DESIGN.with_name("firm_test.json")


def override_nll(rows):
    n = data.SPEC["design"]["override"]
    if not rows or any(
        v.shape != (n, 1) or not np.isfinite(v).all() or (v > 0).any() for v in rows.values()
    ):
        raise ValueError("All plain answer scores are required")
    return {arm: float(-np.mean(values)) for arm, values in rows.items()}


def arm_set():
    table = metrics.table_inputs(np.zeros((1, len(metrics.PROBES))))
    soft = {k + "_" + cue for k in ("codebook", "codebook_shuffled") for cue in table}
    return set(metrics.SPEC["core"]) | set(metrics.SPEC["reference"]) | soft


def audit_baselines(parts, projections, outputs):
    for name in ["text", "codebook_constant_half", "codebook_shuffled_constant_half"]:
        for a, b in parts["pairs"]:
            if not np.array_equal(outputs[name][a], outputs[name][b]):
                raise ValueError("Predictions with identical inputs must be identical")
    hard = metrics.table_inputs(projections)["wide_hard"].argmax(1)
    for i, r in enumerate(parts["clips"]):
        for table in ("codebook", "codebook_shuffled"):
            observed = outputs[table + "_requested"][i]
            if r["delivery"] not in metrics.ORDER:
                raise ValueError("Invalid requested delivery")
            predicted = outputs[table + "_wide_hard"][i]
            if not np.isfinite(predicted).all() or not np.isfinite(observed).all():
                raise ValueError("Invalid table evaluation")
            if hard[i] == metrics.ORDER.index(r["delivery"]) and not np.allclose(
                observed, predicted, rtol=0, atol=1e-6
            ):
                raise ValueError(
                    "Matching requested and predicted classes must yield the same likelihood"
                )


def sensitivity(parts, estimates, correct):
    pairs, _, _ = metrics.selection(parts)
    keep = correct[pairs].all(1)
    if not keep.any():
        return None
    selected = np.flatnonzero(keep)
    ids = pairs[selected].flatten()
    subset = {
        "clips": [parts["clips"][i] for i in ids],
        "pairs": list(zip(range(0, len(ids), 2), range(1, len(ids), 2), strict=True)),
        "choices": parts["choices"],
    }
    p, indices, groups = metrics.selection(subset)
    values = {k: metrics.margin(v[ids], p, indices) for k, v in estimates.items()}
    return {k: metrics.summarize(v, values["text"], p, groups) for k, v in values.items()}


def evaluate(outputs, mask, blind, oracle, passed):
    if any(set(x) != set(playback.VIEWS) for x in (outputs, blind, oracle)):
        raise ValueError("Incomplete transfer panel")
    if mask.dtype.kind != "b" or mask.shape != (58,):
        raise ValueError("Incomplete recognition mask")
    head = {}
    replies = {}
    expected = arm_set()
    for view in playback.VIEWS:
        if set(blind[view]) != expected or set(oracle[view]) != {
            "codebook_requested",
            "codebook_shuffled_requested",
        }:
            raise ValueError("Incomplete certainty conditions")
        scores = blind[view] | oracle[view]
        parts, _, projections = outputs[view]
        audit_baselines(parts, projections, scores)
        if view == "override":
            replies[view] = {"training_only": True, "nll": override_nll(scores)}
            continue
        head[view] = metrics.probe_report(projections, parts)
        replies[view] = metrics.comparison(parts, scores, local=view != "val")
        if view == "val":
            head["both_exact_val"] = metrics.probe_report(projections, parts, mask[48:52])
            replies["both_exact_val"] = sensitivity(parts, scores, mask[48:52])
    acoustic = rank.gate(
        head["full"]["arms"], head["val"]["arms"][rank.PRIMARY]["direction"], passed
    )
    response = metrics.reply_screen(replies["full"]["arms"], replies["val"]["arms"], passed)
    return {
        "asr_pass": bool(passed),
        "tone": head,
        "replies": replies,
        "gates": {"acoustic": acoustic, "reply": response},
        "reused_personal_development": True,
        "speaker_independent": False,
        "free_generation_evaluated": False,
        "requested_styles_only": True,
        "promotion": False,
    }


def score():
    ps = data.ps
    locks = {
        str(p): ps.committed(p)
        for p in (playback.BLIND, playback.ORACLE, Path("scripts/v6_firm_evaluate.py"))
    }
    pack = playback.inputs()
    scores = playback.replay(pack, False)
    reference = playback.replay(pack, True)
    source = ps.checked(data.sources.ASR, ps.committed(data.sources.ASR))
    result = evaluate(pack[0], pack[2], scores, reference, source["result"]["pass"])
    ps.write_json(SCORE, {"locks": locks} | result)
    print(result["gates"])
    for key in ("tone", "replies"):
        print(
            key,
            {
                k: [a["direction"], a["both"], a["reversed"]]
                for k, a in result[key]["full"]["arms"].items()
            },
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        score()
