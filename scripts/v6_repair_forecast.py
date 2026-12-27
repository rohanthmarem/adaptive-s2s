from __future__ import annotations

import hashlib
import json
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.v6_turn_warning_data import (
    ARCHIVE,
    CACHE,
    CFG,
    END,
    EXP,
    GAP,
    STATES,
    Corpus,
    Prefix,
    archived_rows,
    checked,
    hash_word,
    histories,
    numeric,
    recognized,
    require,
)
from scripts.v6_turn_warning_model import (
    CounterTimes,
    days,
    direct,
    fit,
    scale,
    timed_predictions,
    weight,
)
from scripts.v6_turn_warning_score import (
    EVAL,
    LIMIT,
    REDUCE,
    censoring,
    score,
    time_sensitivity,
)

PLAN = json.loads((EXP / "repair_forecast_plan.json").read_bytes())
ARMS = PLAN["arms"]
TARGET = {
    "complete": 0,
    "no match": 1,
    "no input": 1,
    "call_end": END,
    "exchange_number_gap": GAP,
}
SPECS = {"log": ["log"], **PLAN["design"]}


def following(turns):
    pending = None
    last = None
    forward = {}
    for turn, status, key in turns:
        require(
            status in STATES and (last is None or turn > last), "Invalid chronology"
        )
        if pending is not None and (turn != last + 1 or status):
            forward[pending] = status if turn == last + 1 else "exchange_number_gap"
            pending = None
        if key is not None:
            require(
                status in ("complete", "no match") and key not in forward,
                "Invalid anchor",
            )
            pending = key
        last = turn
    if pending is not None:
        forward[pending] = "call_end"
    future = "call_end"
    for turn, status, key in reversed(turns):
        if last is not None and last > turn + 1:
            future = "exchange_number_gap"
        if key is not None:
            require(forward[key] == future, "Future status recount disagrees")
        future = status or future
        last = turn
    return forward


def join(rows, metadata, expected_rows):
    positions = {(m["call"], m["turn"]): i for i, m in enumerate(metadata)}
    require(len(positions) == len(metadata), "Duplicate clip")
    calls = sorted({m["call"] for m in metadata})
    sessions = {k: i for i, k in enumerate(calls)}
    order = sorted({m["file"].split("/")[0] for m in metadata})
    calendar = {}
    state = {k: Prefix() for k in calls}
    timeline = {k: [] for k in calls}
    used = set()
    features = {}
    crosscheck = {s: Counter() for s in TARGET if s in STATES}
    counters = {}
    count = 0
    for row in rows:
        count += 1
        require(len(row) == 60, "Changed schema")
        c = int(row[0])
        if c not in sessions:
            continue
        turn, status = int(row[47]), row[3]
        idx = positions.get((c, turn))
        require(
            (idx is not None) == (status in ("complete", "no match")),
            "Missing or extra recording",
        )
        if idx is not None:
            m = metadata[idx]
            require(
                idx not in used
                and m["file"] == row[54]
                and m["asr"] == hash_word(recognized(row))
                and m["barge_in"] == int(row[16])
                and m["low_asr_confidence"] == -float(row[20]),
                "Clip mismatch",
            )
            used.add(idx)
            day = order.index(m["file"].split("/")[0])
            require(calendar.setdefault(c, day) == day, "Call crossed days")
        values = state[c].consume(
            {k: row[k] for k in CFG["features"]["indices_zero_based"]}
        )
        if values is not None:
            require(idx is not None, "Missing anchor")
            features[idx] = values
        timeline[c].append((turn, status, idx if values is not None else None))
        current = [numeric(row[k]) for k in (4, 7, 10, 13)]
        if c in counters and counters[c][0] == turn - 1 and status:
            counts = crosscheck[status]
            counts["adjacent"] += 1
            expected = [
                status == "complete",
                status == "no input",
                status == "no match",
                TARGET[status],
            ]
            for field, old, new, increment in zip(
                ("accepted", "timeouts", "rejects", "combined"),
                counters[c][1],
                current,
                expected,
                strict=True,
            ):
                counts[field + "_matching"] += int(new - old == increment)
        counters[c] = (turn, current)
    require(count == expected_rows and len(used) == len(metadata), "Wrong coverage")
    events = {
        key: status
        for turns in timeline.values()
        for key, status in following(turns).items()
    }
    ids = sorted(features)
    require(
        events.keys() == features.keys()
        and ids == [i for k in calls for _, _, i in timeline[k] if i is not None],
        "Join order changed",
    )
    day = np.array([calendar[metadata[i]["call"]] for i in ids])
    call = np.array([sessions[metadata[i]["call"]] for i in ids])
    log, words = zip(*(features[i] for i in ids), strict=True)
    return (
        np.array(ids),
        day,
        call,
        np.array([events[i] for i in ids]),
        np.asarray(log, float),
        np.stack(words),
        {k: dict(v) for k, v in crosscheck.items()},
    )


def corpus(day, call, events, log, words, values):
    require(
        values.shape == (len(day), 3) and np.isfinite(values).all(),
        "Incomplete voice evidence",
    )
    first = np.r_[True, call[1:] != call[:-1]]
    voice = np.column_stack((values, values[:, 1] - values[:, 0]))
    previous, means, _ = histories(voice, call)
    residual = voice - means
    residual[first] = 0
    blocks = {
        "log": log,
        "words": words,
        "joint_past": np.column_stack((previous, means)),
        "lag": np.column_stack((previous, previous - means)),
        "joint": np.column_stack((voice, residual)),
    }
    complete = log[:, 0].astype(bool)
    y = np.array([TARGET[event] for event in events])
    return Corpus(day, call, y, (~complete).astype(int), complete, first, blocks)


def read():
    for path, digest in PLAN["frozen_sha256"].items():
        checked(Path(path), digest)
    spec = PLAN["data"]
    source = json.loads((EXP / "lego_plan.json").read_bytes())
    seal = json.loads((EXP / "lego_predictions.json").read_bytes())
    index = json.loads(checked(CACHE / "index.json", spec["index"]).read_bytes())
    require(
        seal["index"] == spec["index"]
        and seal["predictions"]["joint"] == spec["joint"]
        and seal["sources"]["fit_joint.pt"] == spec["checkpoint"]
        and len(index["meta"]) == source["clips"],
        "Wrong forecast seal",
    )
    with zipfile.ZipFile(ARCHIVE) as archive:
        doc = PLAN["primary_document"]
        require(
            hashlib.sha256(archive.read(doc["archive_member"])).hexdigest()
            == doc["sha256"],
            "Changed documentation",
        )
        ids, day, call, events, log, words, counters = join(
            archived_rows(archive, "interactions", source["csv"]),
            index["meta"],
            spec["rows"],
        )
    with np.load(
        checked(CACHE / "joint.npz", spec["joint"]), allow_pickle=False
    ) as pack:
        require(
            str(pack["index"]) == spec["index"]
            and json.loads(str(pack["inputs"])) == seal["sources"],
            "Stale forecasts",
        )
        values = pack["pred"].astype(float)
    require(
        values.shape == (source["clips"], 3) and np.isfinite(values).all(),
        "Invalid predictions",
    )
    data = corpus(day, call, events, log, words, values[ids])
    require(
        len(ids) == spec["anchors"]
        and len(set(call)) == spec["voice_calls"]
        and np.bincount(day[data.first]).tolist()
        == CFG["partition"]["voice_calls_before_outcome_censoring"],
        "Incorrect membership",
    )
    return data, events, counters


def workspace(blocks):
    size = max(sum(blocks[k].shape[1] for k in keys) for keys in SPECS.values())
    return np.empty((len(blocks["log"]), size), float)


def predict(blocks, train, held, labels, calls, buffer=None):
    ids = np.r_[train, held]
    w = weight(calls)
    n = len(train)
    require(
        n == len(labels) == len(calls) and np.isin(labels, [0, 1]).all(),
        "Invalid training sample",
    )
    if buffer is None:
        buffer = workspace(blocks)
    rows = {"training_prevalence": np.full(len(held), direct(w, labels))}
    steps = {}
    costs = {}
    previous = []
    for name, keys in SPECS.items():
        start = 0
        for j, key in enumerate(keys):
            raw = blocks[key]
            stop = start + raw.shape[1]
            if keys[: j + 1] != previous[: j + 1]:
                part = buffer[: len(ids), start:stop]
                if key == "words":
                    for a in range(0, len(ids), 128):
                        part[a : a + 128] = raw[ids[a : a + 128]]
                else:
                    scale(raw, w, ids, part)
            start = stop
        x = buffer[: len(ids), :start]
        beta, steps[name] = fit(x[:n], labels, w)
        rows[name], costs[name] = timed_predictions(x[n:], beta)
        previous = keys
    require(
        list(rows) == ARMS and all(((v > 0) & (v < 1)).all() for v in rows.values()),
        "Incomplete forecast",
    )
    return rows, steps, costs


def roll(data, fixed, buffer):
    tables = {k: np.full(len(data.day), np.nan) for k in ARMS}
    membership = np.zeros(len(data.day), int)
    audit = []
    timing = CounterTimes()
    for train, held in days(data, fixed):
        start = time.monotonic()
        rows, steps, costs = predict(
            data.blocks, train, held, data.target[train], data.call[train], buffer
        )
        timing.add(costs, time.monotonic() - start, len(held))
        for key, row in rows.items():
            tables[key][held] = row
        membership[held] += 1
        audit.append(
            {
                "fit_calls": len(set(data.call[train])),
                "fit_rows": len(train),
                "held_calls": len(set(data.call[held])),
                "all_opportunities": len(held),
                "steps": steps,
            }
        )
    require(
        np.array_equal(membership, data.day >= (4 if fixed else 2)),
        "Overlapping or missing forecasts",
    )
    return tables, audit, timing.summary()


def evaluate(data, events, tables, draws=EVAL["draws"]):
    offered = np.isfinite(tables["joint"])
    require(
        all(np.array_equal(np.isfinite(p), offered) for p in tables.values()),
        "Arm coverage drift",
    )
    known = offered & (data.target >= 0)
    panels = {
        name: score(data, tables, selection, ARMS, draws)
        for name, selection in {
            "all": known,
            "current_complete": known & data.recognized,
            "current_no_match": known & ~data.recognized,
            "first_spoken": known & data.first,
        }.items()
    }
    totals = panels["all"]
    weights = weight(data.call[known])
    for key, p in tables.items():
        totals["arms"][key]["call_mean_risk_minus_rate"] = direct(
            weights, p[known] - data.target[known]
        )
    counts = {}
    target = data.target[known]
    reduction = weights * (
        (tables["past"][known] - target) ** 2 - (tables["joint"][known] - target) ** 2
    )
    for value, outcome in TARGET.items():
        mask = offered & (events == value)
        counts[value] = {
            "n": int(mask.sum()),
            "alerts": {key: int((p[mask] >= LIMIT).sum()) for key, p in tables.items()},
            "contribution_to_primary_brier_gain": float(reduction[mask[known]].sum())
            if outcome >= 0
            else None,
        }
    attributed = sum(
        item["contribution_to_primary_brier_gain"] or 0 for item in counts.values()
    )
    require(
        abs(attributed - totals["gains"]["joint_over_past"][REDUCE]["estimate"])
        < 1e-12,
        "Mismatched Brier components",
    )
    fail = counts["no input"]["n"] + counts["no match"]["n"]
    require(
        fail == totals["positives"]
        and totals["scored"] == counts["complete"]["n"] + fail
        and sum(x["n"] for x in counts.values()) == int(offered.sum()),
        "Lost failures",
    )
    bounds = censoring(data, tables, offered)
    bounds["excluded"] = {
        k: bounds["excluded"][k] for k in PLAN["outcome"]["competing"]
    }
    return {
        "panels": panels,
        "components": counts,
        "censoring": bounds,
        "date_checks": time_sensitivity(data, tables, known),
        "fingerprints": {
            k: hashlib.sha256(p[offered].round(12).astype("<f8").tobytes()).hexdigest()
            for k, p in tables.items()
        },
    }


def study(data, events, counters, draws=EVAL["draws"]):
    results = {
        "source_status_counter_audit": counters,
        "all_anchors": dict(Counter(events.tolist())),
        "voice_calls": len(set(data.call)),
        "feature_widths": {k: v.shape[1] for k, v in data.blocks.items()},
    }
    timing = {}
    common = None
    buffer = workspace(data.blocks)
    for mode in ("expanding", "transport"):
        rows, folds, timing[mode] = roll(data, mode == "transport", buffer)
        same = np.stack([rows[k][data.day == 4] for k in ARMS])
        if common is None:
            common = same
        else:
            require(
                np.array_equal(common, same), "Future observations affected predictions"
            )
        results[mode] = evaluate(data, events, rows, draws) | {"folds": folds}
    forward = results["expanding"]["panels"]
    gains = forward["all"]["gains"]
    primary = gains["joint_over_past"][REDUCE]
    tests = [
        primary["paired95"][0] > 0,
        gains["joint_over_lag"][REDUCE]["paired95"][0] > 0,
        gains["joint_over_base"][REDUCE]["estimate"] > 0,
        results["transport"]["panels"]["all"]["gains"]["joint_over_past"][REDUCE][
            "estimate"
        ]
        > 0,
        forward["current_complete"]["gains"]["joint_over_past"][REDUCE]["estimate"] > 0,
    ]
    results["decision"] = {
        "primary": primary,
        "criteria": dict(
            zip(PLAN["evaluation"]["research_signal_bar"], tests, strict=True)
        ),
        "all_passed": all(tests),
        "common_day_parity": len(ARMS),
        "live": False,
    }
    return {"results": results, "timing": timing}
