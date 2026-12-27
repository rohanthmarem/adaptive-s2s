from __future__ import annotations

import json
import os
import subprocess
from collections import defaultdict
from time import perf_counter_ns
from zipfile import ZipFile

import numpy as np

from scripts.reasoning_contrast_events import collect
from scripts.reasoning_contrast_policy import (
    Head,
    attribute,
    choose_slot,
    context_features,
    fit_arms,
    logits,
    tick_features,
    word_features,
)
from scripts.reasoning_contrast_source import (
    ARCHIVE,
    CACHE,
    FRAME,
    INPUTS,
    INVENTORY,
    TICK,
    TRAIN,
    collides,
    conversation,
    meetings,
)
from scripts.reasoning_floor_data import (
    EXPERIMENT,
    ROOT,
    digest,
    frame_offset,
    frame_path,
    line,
    save,
    sha,
)

SPEC = EXPERIMENT / "contrast_protocol.json"
LOCK = EXPERIMENT / "contrast_lock.json"
WEIGHTS = CACHE / "heads.json"
CONTEXT_SCORES = CACHE / "context_scores.json"


def tracked(path):
    name = str(path.relative_to(ROOT))
    stored = subprocess.run(
        ["git", "show", f"HEAD:{name}"],
        check=True,
        stdin=subprocess.DEVNULL,
        timeout=5,
        capture_output=True,
    )
    if stored.stdout != path.read_bytes():
        raise ValueError(f"Uncommitted evaluation dependency {name}")
    return digest(path)


def verify():
    if (
        os.getpriority(os.PRIO_PROCESS, 0) < 19
        or os.environ.get("OPENBLAS_NUM_THREADS") != "1"
    ):
        raise SystemExit("Use the guarded study entry point")
    tracked(SPEC)
    protocol = json.loads(SPEC.read_text())
    for path, pin in protocol["code"].items():
        if tracked(ROOT / path) != pin:
            raise ValueError(f"Source changed after protocol freeze {path}")
    inventory = json.loads(INVENTORY.read_text())
    for file, pin in inventory["local_files"].items():
        if digest(ROOT / file) != pin:
            raise ValueError(f"Source changed after inventory {file}")
    if (
        digest(INPUTS) != inventory["trials"]["payload"]
        or digest(TRAIN) != protocol["training_labels"]
    ):
        raise ValueError("Unexpected target projections")


def by_team():
    grouped = defaultdict(list)
    for meeting in meetings():
        grouped[meeting["team"]].append(meeting)
    return grouped


def trials():
    with INPUTS.open() as raw:
        return [json.loads(r) for r in raw]


def partial_evidence(head, matrix, columns):
    ablated = np.array(matrix, dtype=float)
    ablated[:, columns] = head.mean[columns]
    return head.score(matrix) - head.score(ablated)


def context_fit():
    rows = [r for r in trials() if r["part"] == "fit"]
    labels = json.loads(TRAIN.read_text())
    if set(labels) != {r["id"] for r in rows}:
        raise ValueError("Unexpected target training split")
    return fit_arms(
        context_features(rows), [labels[r["id"]] == "Alternative" for r in rows]
    )


def context_predict(heads):
    rows = [r for r in trials() if r["part"] != "fit"]
    features = context_features(rows)
    scores = logits(heads, features)
    scores["sound_contribution"] = partial_evidence(
        heads["joint"], features["joint"], slice(0, 2)
    )
    save(
        CONTEXT_SCORES,
        {
            r["id"]: {
                name: round(float(values[i]), 8) for name, values in scores.items()
            }
            for i, r in enumerate(rows)
        },
    )
    return digest(CONTEXT_SCORES)


def read_clock(session):
    path = frame_path(session["meeting"])
    with path.open("rb") as source:
        offset = frame_offset(source, session["ticks"])
    if path.stat().st_size != offset + session["ticks"] * TICK * 42 * 2:
        raise ValueError("Incomplete tick stream")
    return np.load(path, mmap_mode="r", allow_pickle=False)


def current_words(archive, session):
    for _, words, _, other in conversation(archive, session):
        previous = 0
        for word in words:
            if word is None:
                continue
            if word.ready and word.recorded(session) and not collides(word, other):
                gap = max(0, min(1000, (word.start - previous) / 1000))
                yield word, gap
            if word.end >= 0:
                previous = word.end


def batches(sessions):
    with ZipFile(ARCHIVE) as archive:
        for session in sessions:
            clock = read_clock(session)
            rows = list(current_words(archive, session))
            for i in range(0, len(rows), 384):
                words, gaps = zip(*rows[i : i + 384])
                indices = np.array([w.block().start for w in words])[
                    :, None
                ] + np.arange(TICK)
                tick = clock[indices]
                yield (
                    session,
                    words,
                    word_features(
                        [w.text for w in words], [w.width for w in words], gaps, tick
                    ),
                    indices,
                    clock,
                )


def fit_ami(sessions):
    if any(s["part"] != "fit" for s in sessions):
        raise ValueError("Only design meetings may be used for fitting")
    truth = collect(sessions)
    labelled = {}
    for key, controls in truth.matches("uniform", limit=8):
        labelled[key] = (True, 1.0)
        for control in controls:
            labelled[control] = (False, 1 / len(controls))
    x = defaultdict(list)
    labels, weights = [], []
    seen = set()
    for _, words, features, _, _ in batches(sessions):
        take = []
        for j, w in enumerate(words):
            if w.key in labelled:
                outcome, weight = labelled[w.key]
                take.append(j)
                labels.append(outcome)
                weights.append(weight)
                seen.add(w.key)
        if take:
            for name, matrix in features.items():
                x[name].append(matrix[take])
    if seen != set(labelled) or len(seen) != len(labels):
        raise ValueError("Candidate index mismatch")
    heads = fit_arms({k: np.vstack(v) for k, v in x.items()}, labels, weights)
    unmarked = set(truth.clean).difference(labelled)
    scores = defaultdict(list)
    for _, words, features, _, _ in batches(sessions):
        take = [i for i, w in enumerate(words) if w.key in unmarked]
        for name, head in heads.items():
            scores[name].append(head.score(features[name][take]))
    gates = {
        name: np.quantile(
            np.concatenate(v), [0.95, 0.99, 0.999], method="higher"
        ).tolist()
        for name, v in scores.items()
    }
    return heads, {
        "positive": sum(labels),
        "negative": len(labels) - sum(labels),
        "nontraining_neutrals": len(unmarked),
        "gates": gates,
    }


def jittered(heads, words, indices, clock):
    selected = np.array([w.width >= 8 * FRAME for w in words])
    for offset, prefix in [(-1, "early"), (1, "late")]:
        for i in np.flatnonzero(selected):
            words[i].block(offset)
        if not selected.any():
            for name in ("stats", "ticks"):
                yield prefix + "_" + name, np.full(len(words), np.nan)
            continue
        shifted = tick_features(clock[indices[selected] + offset])
        for name, x in shifted.items():
            out = np.full(len(words), np.nan)
            out[selected] = heads[name].score(x)
            yield prefix + "_" + name, out


def predictions(team):
    return CACHE / (team + ".npz")


def predict_ami(heads, team, sessions):
    names, records, columns = [], [], None
    for _, words, features, indices, clock in batches(sessions):
        scores = logits(heads, features)
        scores["sound_contribution"] = partial_evidence(
            heads["joint"], features["joint"], slice(2, None)
        )
        scores.update(jittered(heads, words, indices, clock))
        if columns is not None and columns != sorted(scores):
            raise ValueError("Arm drift")
        columns = sorted(scores)
        names.extend(sha(w.key) for w in words)
        records.append(np.column_stack([scores[k] for k in columns]))
    if len(names) != len(set(names)):
        raise ValueError("Duplicate prediction")
    output = predictions(team)
    temporary = output.with_suffix(".tmp")
    with temporary.open("wb") as sink:
        np.savez(
            sink,
            names=np.array(names, dtype="S64"),
            arms=np.array(columns),
            values=np.vstack(records).round(8),
        )
    if output.exists() and digest(output) != digest(temporary):
        raise ValueError("Different predictions for a locked team")
    temporary.replace(output)
    return {"rows": len(names), "sha256": digest(output)}


def speed(context, ami, design):
    examples = [r for r in trials() if r["part"] == "fit"]
    _, words, _, ix, clock = next(batches(design))
    ticks = np.array(clock[ix])
    context_times, repair_times = [], []
    for j in range(600):
        example = examples[j % len(examples)]
        i = j % len(words)
        before = perf_counter_ns()
        value = context["joint"].score(context_features([example])["joint"])[0]
        attribute(example["phrase"], value)
        mid = perf_counter_ns()
        value = ami["ticks"].score(tick_features(ticks[i : i + 1])["ticks"])[0]
        choose_slot([words[i].text], [value])
        after = perf_counter_ns()
        if j >= 100:
            context_times.append(mid - before)
            repair_times.append(after - mid)
    return {
        k: np.round(np.percentile(np.asarray(ts) / 1000, [50, 95]), 3).tolist()
        for k, ts in (("context", context_times), ("repair", repair_times))
    }


def seal():
    verify()
    groups = by_team()
    design = groups["team_05"]
    context = context_fit()
    ami, details = fit_ami(design)
    save(
        WEIGHTS,
        {
            label: {name: head.export() for name, head in family.items()}
            for label, family in (("contrast", context), ("repair", ami))
        },
    )
    cold = json.loads(WEIGHTS.read_text())
    context, ami = [
        {k: Head.read(v) for k, v in cold[name].items()}
        for name in ("contrast", "repair")
    ]
    lock = {
        "protocol": digest(SPEC),
        "trained": digest(WEIGHTS),
        "ami_fit": details,
        "ami_clocks": {
            s["meeting"]: digest(frame_path(s["meeting"]))
            for sessions in groups.values()
            for s in sessions
        },
        "held_context": context_predict(context),
        "held_ami": {
            team: predict_ami(ami, team, sessions)
            for team, sessions in groups.items()
            if sessions[0]["part"] == "test"
        },
    }
    for path, expected in json.loads(SPEC.read_text())["clock_amendment"][
        "unchanged"
    ].items():
        if digest(ROOT / path) != expected:
            raise ValueError(f"Pre-amendment output changed {path}")
    save(LOCK, lock)
    benchmark = speed(context, ami, design)
    timing = CACHE / "speed.json"
    if not timing.exists():
        save(
            timing,
            {
                "median_p95_us": benchmark,
                "frozen_heads": digest(WEIGHTS),
                "warmup": 100,
                "calls": 500,
            },
        )
    print(
        line(
            {
                "held_ami": lock["held_ami"],
                "lock": digest(LOCK),
                "microseconds": benchmark,
            }
        ),
        end="",
    )
