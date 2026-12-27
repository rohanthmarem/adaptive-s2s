import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts import ears_protocol as ep
from scripts import ears_voice_data as data
from scripts import ears_voice_features as features
from scripts import ears_voice_fit as fit
from scripts import ears_voice_questions as eq
from scripts import ears_voice_reference as reference
from scripts.v6_cache import digest

SELECTION = ep.BASE / "voice_decision.json"
LIMITS = {
    "whisper_score": 0.22,
    "voiced_fraction": 0.12,
    "mood": 0.18,
    "strong_proxy": 0.50,
    "internal_gap_s": 0.36,
    "confirmed_filler": 0.80,
    "slow": 2.9,
    "fast": 5.9,
    "flat_semitones": 3.5,
    "exaggerated_semitones": 8.0,
    "sarcastic_rate": 4.0,
}
ROUTES = {
    "primary": "small",
    "baseline": "v5",
    "energy": "energy",
    "acoustics": "causal42",
    "scale": "large",
    "adapted": "joint",
}


@dataclass(frozen=True)
class Signal:
    style: np.ndarray
    mood: np.ndarray
    loud: float
    filler: float | None
    cues: features.Cues

    def __post_init__(self):
        for dist, n in [(self.style, len(data.STYLES)), (self.mood, len(fit.MOODS))]:
            if dist.shape != (n,) or not np.isclose(dist.sum(), 1) or (dist < 0).any():
                raise ValueError("Invalid posterior")
        probabilities = [self.loud, self.cues.periodic]
        if self.filler is not None:
            probabilities.append(self.filler)
        if not np.isfinite(self.cues).all() or any(
            not 0 <= p <= 1 for p in probabilities
        ):
            raise ValueError("Invalid measure")


def combine(signals):
    if not signals or any(s.cues != signals[0].cues for s in signals):
        raise ValueError("Different source audio")
    filler = [s.filler for s in signals if s.filler is not None]
    return Signal(
        np.mean([s.style for s in signals], axis=0),
        np.mean([s.mood for s in signals], axis=0),
        float(np.mean([s.loud for s in signals])),
        float(np.mean(filler)) if filler else None,
        signals[0].cues,
    )


def signals(arm):
    rows, x, events, aux = fit.bank(data.TEST, arm)
    (style, mood, effort), _ = fit.load(arm)
    posteriors = style.posterior(x), mood.posterior(x), effort.posterior(x)[:, 1]
    return rows, [
        Signal(
            s,
            m,
            float(e),
            float(event[1]) if arm in features.EVENTS else None,
            features.Cues(*map(float, cue)),
        )
        for s, m, e, event, cue in zip(*posteriors, events, aux, strict=True)
    ]


def irony(cues):
    if 0 < cues.span < LIMITS["flat_semitones"]:
        return "deadpan"
    if (
        cues.span >= LIMITS["exaggerated_semitones"]
        and cues.rate < LIMITS["sarcastic_rate"]
    ):
        return "sarcastic"
    return "sincere"


def label(task, feature, signal):
    cues = signal.cues
    if task == "emotion":
        return fit.MOODS[int(signal.mood.argmax())]
    if task == "vocal_effort":
        return "loud" if signal.loud >= LIMITS["strong_proxy"] else "normal"
    if task == "speaking_rate":
        if cues.rate < LIMITS["slow"]:
            return "slow"
        return "fast" if cues.rate > LIMITS["fast"] else "normal"
    if task == "sarcasm":
        return irony(cues)
    if task == "sarcastic":
        positive = irony(cues) != "sincere"
    elif task == "sounds_emotion":
        positive = signal.mood[fit.MOODS.index(feature)] >= LIMITS["mood"]
    elif task == "whispering":
        positive = (
            signal.style[data.STYLES.index("whisper")] >= LIMITS["whisper_score"]
            or cues.periodic < LIMITS["voiced_fraction"]
        )
    elif task == "hesitant":
        positive = cues.gap + 1e-7 >= LIMITS["internal_gap_s"] or (
            signal.filler is not None and signal.filler >= LIMITS["confirmed_filler"]
        )
    else:
        raise ValueError(f"Unknown task {task}")
    return "yes" if positive else "no"


def decide(task, query, parts):
    if task == "style_clip":
        a, b = parts
        return query.choice(
            fit.relation(a.style, b.style, data.STYLES.index(query.feature))
        )
    (signal,) = parts
    return query.choice(label(task, query.feature, signal))


def bundle(questions, pieces, signals):
    if len(pieces) != len(signals):
        raise ValueError("Signal count changed")
    start = 0
    groups = []
    for q in questions:
        stop = start + 1 + (q.task == "style_clip")
        if stop > len(pieces) or any(
            (r["set"], r["row"], r["position"]) != (*q.key, j)
            for j, r in enumerate(pieces[start:stop])
        ):
            raise ValueError("Unexpected row order")
        groups.append(signals[start:stop])
        start = stop
    if start != len(pieces):
        raise ValueError("Unexpected additional recordings")
    return groups


def predict(questions, groups, order):
    if sorted(order) != list(range(len(questions))) or len(groups) != len(questions):
        raise ValueError("Bad order")
    return [
        decide(q.task, eq.ask(q), groups[i])
        for q, i in zip(questions, order, strict=True)
    ]


def write(path, questions, values):
    records = [
        json.dumps({"set": q.name, "row": q.row, "choice": v}) + "\n"
        for q, v in zip(questions, values, strict=True)
    ]
    ep.parse(records, questions)
    body = "".join(records)
    if path.exists():
        if path.read_text() != body:
            raise ValueError(f"Prediction changed: {path}")
    else:
        with path.open("x") as output:
            output.write(body)


def plan():
    if reference.report() != json.loads(reference.OUTPUT.read_bytes()):
        raise ValueError("Training outputs changed")
    return {
        "hashes": {
            str(p): digest(p)
            for p in [
                reference.OUTPUT,
                Path(__file__),
                Path(eq.__file__),
                data.PLAN,
                ep.PLAN_FILE,
            ]
        },
        "limits": LIMITS,
        "comparison_tie_absolute_delta_exclusive": fit.THRESHOLD,
        "readouts": ROUTES,
        "stack": list(data.SPEC["backbones"]),
        "event_average": list(features.EVENTS),
        "shuffle_unit": "within_task_whole_item_no_shared_audio",
        "no_audio": "uniform_random",
        "seeds": data.SPEC["random"],
        "target_adaptation": False,
    }


def generate():
    if json.loads(SELECTION.read_bytes()) != plan():
        raise ValueError("Decision protocol changed")
    questions = ep.subset(ep.inventory(), "voice")
    order = list(range(len(questions)))
    results = {}
    outputs = {}
    pieces = None
    for name, arm in ROUTES.items():
        rows, s = signals(arm)
        if pieces is None:
            pieces = rows
        if pieces != rows:
            raise ValueError("Inconsistent rows")
        groups = bundle(questions, rows, s)
        results[name] = predict(questions, groups, order)
        if name == "primary":
            moved = eq.reorder(questions, data.SPEC["random"]["shuffled"])
            results["shuffled"] = predict(questions, groups, moved)
        outputs[arm] = s
    stack = [
        combine(item)
        for item in zip(*(outputs[a] for a in data.SPEC["backbones"]), strict=True)
    ]
    results["stack"] = predict(questions, bundle(questions, pieces, stack), order)
    rng = random.Random(data.SPEC["random"]["silent"])
    results["silent"] = [rng.randrange(len(q.options)) for q in questions]
    if results.keys() != data.SPEC["arms"].keys():
        raise ValueError("Arm list changed")
    root = ep.FOLDERS["voice"]
    root.mkdir(parents=True, exist_ok=True)
    for name, values in results.items():
        write(root / (name + ".jsonl"), questions, values)
    receipt, _ = ep.part(root, questions, results)
    print(receipt["rows"], sorted(receipt["sha256"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["plan", "predict"])
    if parser.parse_args().action == "plan":
        ep.write(SELECTION, plan())
        print(digest(SELECTION))
    else:
        generate()
