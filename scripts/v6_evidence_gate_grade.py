import numpy as np

from scripts import v6_span_reply_grade as prior
from scripts import v6_span_reply_score as span
from scripts.v6_span_reply_score import base, committed, delivery, speech


def paired(a, b, index):
    if (
        index.ndim != 2
        or index.shape[0] != 32
        or a.shape != b.shape
        or a.dtype != bool
        or b.dtype != bool
    ):
        raise ValueError("Expected two aligned arrays and 32 topic groups")
    draws = np.random.Generator(np.random.PCG64(296461)).integers(0, 32, (10000, 32))
    return base.paired(a[index], b[index], draws)


def confusion(gate, rows, available):
    truth = np.asarray(available)
    if truth.dtype != bool or truth.shape != (len(rows),):
        raise ValueError("Evidence outcomes are not aligned")
    predicted = np.asarray([gate.permits(row) for row in rows])
    return {
        "available": int(truth.sum()),
        "absent": int((~truth).sum()),
        "false_veto": int((truth & ~predicted).sum()),
        "false_permit": int((~truth & predicted).sum()),
    }


def compare_text(priors, systems, gates, codec):
    from scripts import v6_step_pointer_inputs as challenge

    prompts, keys = base.data.blind(), base.data.dev_key()
    base.check_order("p46", prompts, priors, codec)
    groups = base.p46._layout(prompts, keys)
    ask, _, _ = base._baseline(keys, groups, codec)
    strict = {}
    reports = {}
    for label, outputs in systems.items():
        selected = base._candidates(outputs["p46"], ask, "span")
        values = base._columns(
            [
                base._row(reply, history, key, codec)
                for reply, history, key in zip(selected, priors, keys, strict=True)
            ]
        )
        strict[label] = values["strict"]
        reports[label] = {
            group: base._totals(values, indices.ravel())
            for group, indices in groups.items()
            if group in ("neither", "saved", "all")
        }
    deltas = {
        k: {
            name: paired(strict["true"], strict[k], indices)
            for name, indices in groups.items()
        }
        for k in ("permuted", "p73")
    }
    d38 = {}
    saved = groups["saved"].ravel()
    for name, indices in challenge.selection(prompts).items():
        use = np.intersect1d(saved, indices)
        if len(use) != 48:
            raise ValueError("D38 support changed")
        a, b = strict["true"][use], strict["p73"][use]
        d38[name] = {
            "before": int(b.sum()),
            "after": int(a.sum()),
            "gains": int((a & ~b).sum()),
            "losses": int((b & ~a).sum()),
        }
    return {
        "totals": reports,
        "paired": deltas,
        "d38": d38,
        "gate": {
            label: confusion(gate, priors, [k.fact is not None for k in keys])
            for label, gate in gates.items()
        },
    }


def compare_speech(panels, systems, gates, codec):
    seal = committed(speech.reader.PRED)
    _, decisions = speech.reader._read_predictions(seal, seal["source"])
    reference = committed(delivery.factor.SCORE)["panels"]
    inputs = {k: speech.corpus.panel(k) for k in ("p45", "novel")}
    tasks = {
        speech.judge.parts(speech.corpus.saved_fact(example.messages))[0]
        for v in inputs.values()
        for example in v
    }
    p43, p46, _ = base.teacher.training()
    training = base._vocab([r.prior for r in p43 + p46], [r.fact for r in p43 + p46])
    weights = speech.grade._bootstrap()
    reports = {}
    for name, examples in inputs.items():
        targets, frames = speech.grade._key(name)
        actions, ties = delivery.routes(
            "matched",
            decisions[name]["matched"],
            targets,
            frames,
            reference[name]["arms"]["matched"],
        )
        outcomes = {}
        for key, output in systems.items():
            cache, masks, *_ = speech._cache(
                name, examples, output[name], "span", codec, tasks, training
            )
            _, outcomes[key] = speech._routed(
                "matched", cache, actions, ties, targets, weights, masks
            )
        reports[name] = {
            "paired": {
                k: speech._paired(outcomes["true"], outcomes[k], weights)
                for k in ("p73", "permuted")
            },
            "gate": {
                k: confusion(gate, panels[name], [True] * len(examples))
                for k, gate in gates.items()
            },
        }
    return reports


def evaluate(source, panels, old, original, outputs, gates, codec):
    saved = committed(prior.run.SCORE)
    if saved["binding"] != prior.binding(source) or saved["result"] != span.evaluate(
        panels, old, original, codec
    ):
        raise ValueError("Frozen P73 score does not reproduce")
    systems = {"p73": old, **outputs}
    current = span.evaluate(panels, outputs["true"], original, codec)
    text = compare_text(panels["p46"], systems, gates, codec)
    audio = compare_speech(panels, systems, gates, codec)
    groups = current["p46"]["arms"]["span"]["groups"]
    checks = {
        "zero_unsupported": groups["neither"]["hallucination"] == 0,
        "all_neither": groups["neither"]["strict"] == 128,
        "positive_neither_lower95": text["paired"]["p73"]["neither"]["rows"]["low"] > 0,
        "no_saved_losses": text["paired"]["p73"]["saved"]["losses"] == 0,
        "no_d38_losses": all(v["losses"] == 0 for v in text["d38"].values()),
        "no_strict_losses_speech": all(
            row["paired"]["p73"]["paired"][metric]["loss"] == 0
            for row in audio.values()
            for metric in ("strict4", "joint8")
        ),
        "p73_screens": current["positive_diagnostic"],
        "above_permuted": any(
            text["paired"]["permuted"][group]["gains"]
            > text["paired"]["permuted"][group]["losses"]
            for group in ("neither", "saved")
        ),
    }
    return {
        "p73_replayed": True,
        "p77": current,
        "text": text,
        "audio": audio,
        "checks": checks,
        "passed": all(checks.values()),
    }
