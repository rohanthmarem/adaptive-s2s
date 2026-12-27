import hashlib
import json
from pathlib import Path

import numpy as np

from scripts import v6_binding_report as source
from scripts import v6_prosem as ps
from scripts import v6_prosem_metrics as metrics

PLAN = ps.RESULTS / "binding_calibration_plan.json"
SPEC = json.loads(PLAN.read_bytes())
OUT = ps.RESULTS / "binding_calibration.json"


def margins(logits, prior=None):
    shape = (len(logits), 2, 2)
    metrics.validate(logits, shape)
    scores = logits.astype(np.float64)
    if prior is not None:
        metrics.validate(prior, shape)
        scores -= prior
    return (scores[:, :, 0] - scores[:, :, 1]) * np.array([1.0, -1.0])


def assess(delta, pairs):
    metrics.validate(delta, (len(delta), 2))
    if (
        pairs.ndim != 2
        or pairs.shape[1] != 2
        or pairs.dtype.kind not in "iu"
        or not pairs.size
        or pairs.min() < 0
        or pairs.max() >= len(delta)
        or np.unique(pairs).size != pairs.size
    ):
        raise ValueError("Need disjoint ordered pairs with in-range indices")
    decisions = delta[pairs] * np.array([1, -1])[None, :, None]
    right = decisions > 0
    return {
        "strict": right.all((1, 2)),
        "reversed": (decisions < 0).all((1, 2)),
        "first": right[:, :, 0].all(1),
        "second": right[:, :, 1].all(1),
        "averaged": (decisions.sum(2) > 0).all(1),
        "hits": right.sum((1, 2)),
        "ties": (decisions == 0).sum((1, 2)),
    }


def methods(outputs, variant):
    audio = outputs["mix"][variant]
    zero = outputs["zero"][variant]
    words = outputs["text"][variant]
    cues = (outputs["wh"][variant].astype(float) + outputs["yn"][variant]) / 2
    scores = {
        "raw": margins(audio),
        "zero": margins(audio, zero),
        "words": margins(audio, words),
        "hints": margins(audio, cues),
        "scrambled": margins(outputs["scrambled"][variant], zero),
        "text": margins(words),
        "null": margins(zero, zero),
    }
    for k in source.SPEC["arms"]:
        if k != "mix":
            scores[k + ".raw"] = margins(outputs[k][variant])
            scores[k + ".words"] = margins(outputs[k][variant], words)
    return scores


def authenticated():
    digests = {name: ps.committed(ps.RESULTS / (name + ".json")) for name in SPEC["base"]}
    if digests != SPEC["base"]:
        raise ValueError("Binding archives changed")
    stamps, outputs = source.sealed()
    prior = source.data.load("test")
    if stamps != prior["stamps"] or list(ps.SPEAKERS) != SPEC["cohort"]["training_sources"]:
        raise ValueError("Binding predictions changed")
    return outputs, prior


def summarize(scores, pairs, published):
    results = {name: assess(arr, pairs) for name, arr in scores.items()}
    report = {
        name: {metric: int(flags.sum()) for metric, flags in record.items()}
        for name, record in results.items()
    }
    if (
        report["raw"]["strict"] != published["both_orders_correct"]
        or report["raw"]["averaged"] != published["mean_margin_both"]
        or report["null"]["ties"] != len(pairs) * 4
        or report["text"]["averaged"]
        or report["text"]["strict"]
    ):
        raise ValueError("Stored counts or script-only controls inconsistent")
    report["native"] = {
        "strict": published["free_both_orders_correct"],
        "hits": published["native_individual"],
    }
    return report, results


def measure():
    outputs, prior = authenticated()
    cohort = SPEC["cohort"]
    variants = source.gpu.variants("test")
    scores = {speaker: {v: methods(rows, v) for v in variants} for speaker, rows in outputs.items()}
    digests = {
        s: {
            v: {
                k: hashlib.sha256(arr.astype("<f8", copy=False).tobytes()).hexdigest()
                for k, arr in vals.items()
            }
            for v, vals in reader.items()
        }
        for s, reader in scores.items()
    }
    keys, panels = source.reference.truth()
    readers = {}
    for speaker, reader in scores.items():
        pairs = source.subset(panels[speaker])
        if (
            len(keys[speaker]) != cohort["held_per_source"]
            or len(pairs) != cohort["eligible_per_reader"]
        ):
            raise ValueError("Changed reader cohort")
        readers[speaker] = {
            v: summarize(reader[v], pairs, prior["readers"][speaker][v]["mix"])[0] for v in variants
        }
    panel = metrics.Panel.merge([panels[s] for s in ps.SPEAKERS])
    pairs = source.subset(panel)
    groups = panel.predicates[pairs[:, 0]]
    if (
        len(pairs) != 2 * cohort["eligible_per_reader"]
        or len(np.unique(groups)) != cohort["groups"]
    ):
        raise ValueError("Missing or overlapping predicate clusters")
    pooled = {}
    effects = {}
    for v in variants:
        combined = {
            k: np.concatenate([scores[s][v][k] for s in ps.SPEAKERS])
            for k in scores[ps.SPEAKERS[0]][v]
        }
        report, flags = summarize(combined, pairs, prior["pooled"][v]["mix"])
        for a, counts in report.items():
            for key, value in counts.items():
                if value != sum(reader[v][a][key] for reader in readers.values()):
                    raise ValueError("Reader and total counts disagree")
        pooled[v] = report
        refs = {name: flags[name]["strict"] for name in ("raw", "words", "hints", "scrambled")}
        refs["exchange"] = flags["zero"]["reversed"]
        effects[v] = {
            name: metrics.clustered_difference(
                flags["zero"]["strict"], control, groups, source.OUTCOME["replicates"]
            )
            for name, control in refs.items()
        }
    variant = SPEC["primary"]["variant"]
    screen = effects[variant]
    gates = {
        "magnitude": screen["raw"]["difference"] >= 0.05,
        "uncertainty": all(screen[x]["ci95"][0] > 0 for x in ("raw", "scrambled", "exchange")),
        "readers": all(
            r[variant]["zero"]["strict"] > r[variant]["raw"]["strict"] for r in readers.values()
        ),
        "polarity": effects["test_polarity"]["raw"]["difference"] > 0,
    }
    ps.write_json(
        OUT,
        {
            "plan": ps.committed(PLAN),
            "program": ps.committed(Path("scripts/v6_binding_calibration.py")),
            "digests": digests,
            "readers": readers,
            "pooled": pooled,
            "effects": effects,
            "gates": gates,
            "passed": all(gates.values()),
        },
    )
    print(gates)


if __name__ == "__main__":
    measure()
