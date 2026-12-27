import argparse
from pathlib import Path

import numpy as np

from scripts import policy_prosem as independent
from scripts import v6_prosem as ps
from scripts import v6_prosem_audio as audio
from scripts import v6_prosem_metrics as metrics
from scripts import v6_prosem_slots as slots


MANUAL = tuple(ps.SPEC["audio"]["other_controls"])


def verify_logits(data, keys):
    if (
        set(data) != {"keys", "logits"}
        or not np.array_equal(data["keys"], keys)
        or data["logits"].dtype != np.float32
    ):
        raise ValueError("Unaligned or unexpected prediction fields")
    metrics.validate(data["logits"], (len(keys), len(ps.LABELS)))
    return data["logits"]


def prediction_set():
    ps.read("dev")
    receipt = ps.read("audio")
    manifest = ps.ROOT / "probe/predictions.json"
    raw = ps.checked(manifest, ps.digest(manifest))
    if (
        raw["dev"] != ps.committed(ps.receipt("dev"))
        or set(raw["files"]) != set(slots.ARMS)
        or tuple(independent.ARMS) != MANUAL
        or tuple(independent.LABELS) != ps.LABELS
        or any(set(v) != set(ps.SPEAKERS) for v in raw["files"].values())
    ):
        raise ValueError("Incorrect development selection or incomplete predictions")
    controls = {
        part: ps.committed(path.relative_to(independent.ROOT))
        for part, path in independent.MANIFESTS.items()
    }
    outputs = {}
    for speaker in ps.SPEAKERS:
        keys = np.array([r["key"] for r in ps.meta("waves", speaker, "test", receipt["files"])])
        scores = {}
        for arm, hashes in raw["files"].items():
            file = ps.split_file("predictions/" + arm, speaker, "test")
            scores[arm] = verify_logits(audio.load(file, hashes[speaker]), keys)
        for arm in MANUAL:
            ids, logits = independent.load_predictions(speaker, arm=arm)
            scores["hand_" + arm] = verify_logits({"keys": ids, "logits": logits}, keys)
        outputs[speaker] = scores
    return {"probes": raw, "controls": controls, "audio": ps.digest(ps.receipt("audio"))}, outputs


def truth():
    receipt = ps.read("audio")
    keys, panels = {}, {}
    for speaker in ps.SPEAKERS:
        reference = ps.meta("holdout", speaker, "test", receipt["files"])
        frames = audio.restore(speaker, "test", receipt)
        if [r["key"] for r in reference] != frames["keys"].tolist():
            raise ValueError("Test order changed")
        keys[speaker] = frames["keys"]
        panels[speaker] = metrics.Panel(
            np.array([r["label"] for r in reference]),
            np.array([r["group"] for r in reference]),
            np.array([r["predicate"] for r in reference]),
            frames["lengths"],
        )
        panel = panels[speaker]
        expected = ps.DATA["splits"]["test"]
        if (
            len(panel.i) != expected["pairs"]
            or len(panel.size) != expected["phrases"]
            or len(set(panel.predicates)) != expected["predicates"]
            or panel.wh_yn.sum() != expected["wh_yn"]
        ):
            raise ValueError("Recording pair inventory changed")
    return keys, panels


def audited(keys, panel, logits):
    result = metrics.summarize(panel, logits)
    check = independent.score_intents(keys, panel.y, panel.groups, keys, logits, lengths=panel.frames)
    for key, alias in [
        ("both", "both_correct"),
        ("exchange", "exchanged_both_correct"),
        ("ordered", "concordance"),
        ("macro_f1", "macro_f1"),
        ("all_readings", "all_correct_scripts"),
        ("conditional", "conditional_both_accuracy"),
        ("order_equal_script", "script_macro_concordance"),
    ]:
        if abs(result[key] - check[alias]) > 1e-12:
            raise ValueError(f"Independent recount disagrees on {key}")
    for ours, theirs in [
        (result["within_tick"], check["within_tick"]),
        (result["wh_yn"], check["intent_pairs"].get("yn_wh")),
    ]:
        if ours.get("n", 0) == 0 and theirs is None:
            continue
        if (
            not theirs
            or ours["n"] != theirs["pairs"]
            or ours["both"] != theirs["both_correct"]
            or abs(ours["ordered"] - theirs["concordance"]) > 1e-12
        ):
            raise ValueError("Independent subset counts disagree")
    if result["confusion"] != check["confusion_true_by_predicted"]:
        raise ValueError("Confusion matrix mismatch")
    return result


def merge(predictions):
    return {
        arm: np.concatenate([predictions[s][arm] for s in ps.SPEAKERS])
        for arm in predictions[ps.SPEAKERS[0]]
    }


def comparison_table(panel, scores, comparisons):
    return {
        f"{key}_vs_{control or 'exchanged'}": metrics.compare(
            panel, scores[key], scores[control] if control else None
        )
        for key, control in comparisons
    }


def score():
    registered = ps.read("predictions")
    stamp, outputs = prediction_set()
    if stamp != registered["artifacts"]:
        raise ValueError("Prediction receipt changed")
    keys, panels = truth()
    panel = metrics.Panel.merge([panels[s] for s in ps.SPEAKERS])
    combined = merge(outputs)
    comparisons = [
        ("small", "v5"), ("wide", "continued"), ("continued", "joint"),
        ("joint", "large"), ("large", "small"), ("wide", "small"),
        ("small", "contour"), ("small", "frames"), ("small", "gain_silence"),
        ("small", "hand_duration"), ("small", "hand_selected"), ("wide", "hand_selected"),
        ("pq", "small"), ("pq", "hand_selected"), ("small_contour", "small"),
        ("small_contour", "hand_selected"), ("hand_selected", "hand_no_pitch"),
        ("hand_final", "hand_initial"),
    ]
    comparisons.extend((arm, None) for arm in ("small", "wide", "pq", "hand_selected"))
    report = {
        "predictions": ps.committed(ps.receipt("predictions")),
        "source": {
            file: ps.committed(Path(file))
            for file in ("scripts/v6_prosem_report.py", "scripts/policy_prosem.py", "scripts/v6_prosem_metrics.py")
        },
        "readers": {
            s: {k: audited(keys[s], panels[s], logits) for k, logits in outputs[s].items()}
            for s in ps.SPEAKERS
        },
        "pooled": {arm: metrics.summarize(panel, logits) for arm, logits in combined.items()},
        "comparisons": comparison_table(panel, combined, comparisons),
    }
    ps.seal("test", report)
    for arm, result in report["pooled"].items():
        print(arm, result["both"], result["exchange"], round(result["ordered"], 4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("freeze", "score"))
    if parser.parse_args().phase == "freeze":
        stamp, predictions = prediction_set()
        ps.seal("predictions", {"artifacts": stamp})
        print(len(predictions), len(next(iter(predictions.values()))))
    else:
        score()
