import argparse
import json
import os
from datetime import UTC, datetime
from time import perf_counter_ns

import action_transfer_replay as prior
import action_transfer_value as v
import action_transfer_value_model as m
import numpy as np
from action_transfer_icsi import digest
from action_transfer_stage import atomic, identifier, read_manifest

FOLDER = m.FOLDER
DEV = FOLDER / "development.json"
DATA = FOLDER / "validation.npz"
VERIFY = FOLDER / "verified.json"


def timestamp():
    return datetime.now(UTC).isoformat(timespec="seconds")


def train():
    if m.LOCK.exists():
        raise ValueError("Selection already frozen")
    tape, inputs, _ = m.replay_set("train")
    service = v.Service.load()
    predictions, fold_hash = m.crossfit(tape, service)
    choices, grid = m.choose(tape, service, predictions)
    del predictions
    m.refit(tape, service, choices, inputs["all_gate_digest"])
    report = {
        "ended_utc": timestamp(),
        "inputs": inputs,
        "code": m.versions(),
        "weights": digest(m.MODELS),
        "service": service.profile(),
        "fold_assignment": fold_hash,
        "selection": choices,
        "grid": grid,
    }
    atomic(m.LOCK, report)
    print("training_lock", digest(m.LOCK))
    for arm, row in choices.items():
        print(arm, row["schedule"], row["ridge"], row["price_ms"], row["oof"]["ms_per_complete"], flush=True)


def draws(tape):
    k = len(tape.turns)
    count = v.SPEC["evaluation"]["draws"]
    boot = np.random.default_rng(v.TRAIN["seed"]).multinomial(k, np.full(k, 1 / k), size=count)
    return np.vstack([np.ones(k), boot])


def contrast(values, reference, turns):
    estimate = (values[:, 0] - reference[:, 0]) / turns
    valid = estimate[1:][np.isfinite(estimate[1:])]
    return {
        "ms_per_complete": float(estimate[0]) if np.isfinite(estimate[0]) else None,
        "paired_95": np.quantile(valid, [0.025, 0.975]).tolist() if valid.size else None,
        "valid_draws": int(valid.size),
    }


def compare(values, turns):
    return {name: contrast(values["unit"], values[name], turns) for name in values if name != "unit"}


def matched_replay(tape, priorities, service, weights):
    totals = tape.totals()
    turns = weights @ tape.turns
    match = {}
    for name, ranking in priorities.items():
        path = v.Frontier.build(ranking, tape, service)
        match[name] = path.match(weights, totals)
    _, sums = v.marks(tape, np.zeros(len(tape.grade), int), service)
    all_work = weights @ sums
    available = v.caps(weights @ totals)[:, 0]
    random = all_work * (available / all_work[:, 1])[:, None]
    if (available > all_work[:, 1]).any():
        raise ValueError("Work budget exceeds all-on cost")
    core = {k: match[k] for k in m.ARMS}
    summary = {}
    for j, key in enumerate(v.MATCH):
        group = {name: values[:, j] for name, values in match.items()}
        quota = v.caps(weights @ totals)
        for row in group.values():
            if j < 3 and not np.allclose(row[:, j + 1], quota[:, j], atol=1e-5):
                raise ValueError(f"Unmatched {key} budget")
            if j == 3 and (row[:, 1:4] > quota + 1e-5).any():
                raise ValueError("Joint rate overshoot")
        summary[key] = {
            "arms": {name: v.describe(val[0], int(turns[0])) for name, val in group.items()},
            "unit_minus": compare(group, turns),
        }
    for name, field, arms in (
        ("both_exact", "canceled", core),
        ("both_false", "false", core),
        ("unit_raw_both", "canceled", {a: core[a] for a in ("unit", "raw")}),
        ("unit_raw_false", "false", {a: core[a] for a in ("unit", "raw")}),
    ):
        summary[name] = both_resources(arms, random, field, turns)
    return summary


def both_resources(core, random, field, turns):
    paired, mix, feasible = v.equalize(core, random, field)
    both = {
        "matched": ["worker_ms", field],
        "possible": bool(feasible[0]),
        "successful_draws": int(feasible[1:].sum()),
        "uninformed": v.describe(random[0], int(turns[0])),
        "arms": {},
        "unit_minus": compare(paired, turns),
    }
    if feasible[0]:
        columns = [1, v.FIELDS.index(field)]
        for name, values in paired.items():
            if not np.allclose(values[feasible][:, columns], paired["unit"][feasible][:, columns], atol=1e-5):
                raise ValueError("Joint resources differ")
            both["arms"][name] = {
                **v.describe(values[0], int(turns[0])),
                "uninformed_probability": float(mix[name][0]),
            }
    return both


def historical(keys):
    record, expected = prior.expected_predictions()
    if keys != record["all_gate_digest"]:
        raise ValueError("Changed validation gates")
    policy = prior.Policy.load()
    if policy.threshold is None:
        raise ValueError("Missing historical operating point")
    started = (expected["base"] >= policy.threshold) & (expected["acoustic"] >= policy.floors["acoustic"])
    baseline = v.pinned("action_transfer_replay_dev")["result"]["timings"]["acoustic_first"]
    if identifier(started.tolist()) != baseline["decision_digest"]:
        raise ValueError("Non-reproducible operating point")
    return np.where(started, 0, v.NEVER)


def predict(tape, configuration):
    scores = {}
    cuts = {}
    with np.load(m.MODELS, allow_pickle=False) as z:
        if z["signature"].item() != configuration["inputs"]["all_gate_digest"]:
            raise ValueError("Unexpected model order")
        layers = {name: m.Layer.load(name, z) for name in m.BLOCKS}
        x, _ = m.matrix("dev", len(tape.grade), layers=layers)
        for arm in m.ARMS:
            selected = configuration["selection"][arm]
            design = x[:, m.design_columns(arm)]
            forecast = m.expectation(design, z[arm + "_weight"], z[arm + "_bias"], z["returns"])
            for schedule in v.TRAIN["schedules"]:
                key = arm if selected["schedule"] == schedule else arm + "_" + schedule
                scores[key] = v.priorities(forecast, selected["price_ms"], schedule == "staged")
                cuts[key] = selected[schedule + "_threshold"]
    return scores, cuts


def evaluate(expected):
    config = m.locked(expected)
    if DEV.exists():
        raise ValueError("Development results already recorded")
    tape, inputs, activity = m.replay_set("dev")
    if inputs["source_digest"] == config["inputs"]["source_digest"]:
        raise ValueError("Overlapping data")
    service = v.Service.load()
    rankings, cuts = predict(tape, config)
    schedules = {k: tape.choose(x, cuts[k]) for k, x in rankings.items()}
    schedules.update(
        previous=historical(inputs["all_gate_digest"]),
        always=np.zeros(len(tape.grade), int),
        off=np.full(len(tape.grade), v.NEVER, int),
    )
    weights = draws(tape)
    sample_turns = weights @ tape.turns
    frozen = {}
    replay = {}
    stress = {}
    for name, step in schedules.items():
        metrics, by_source = v.marks(tape, step, service)
        metrics["action_digest"] = identifier(step.tolist())
        metrics["unknown_with_annotation"] = int(
            np.sum((step < v.NEVER) & ~tape.possible & ~tape.canceled & activity)
        )
        metrics["potential_with_annotation"] = int(np.sum((step < v.NEVER) & tape.possible & activity))
        frozen[name] = metrics
        replay[name] = weights @ by_source
        if name in (*m.ARMS, "previous", "always"):
            stress[name] = v.service_stress(tape, step, service)
            metrics["shorter_quiet_ms_per_complete_same_eligibility"] = v.shorter_waits(tape, step, service)
    balances = matched_replay(tape, rankings, service, weights)
    m.draft.save(
        DATA, inputs["all_gate_digest"], **schedules, **{"priority_" + k: x for k, x in rankings.items()}
    )
    report = {
        "ended_utc": timestamp(),
        "code": m.versions(),
        "lock_sha256": expected,
        "raw_decisions_sha256": digest(DATA),
        "inputs": inputs,
        "service": service.profile(),
        "limits": v.caps(tape.totals().sum(axis=0)).tolist(),
        "frozen": frozen,
        "frozen_unit_minus": compare(replay, sample_turns),
        "matched": balances,
        "readiness": stress,
        "verified_prompt_matches": None,
        "new_model_decodes": 0,
        "actual_speech_releases": 0,
        "held_files_opened": 0,
    }
    atomic(DEV, report)
    print("development", digest(DEV))
    for key in ("unit", "raw", "duration", "unit_once", "unit_staged", "previous"):
        if key in frozen:
            print(key, frozen[key]["launched"], frozen[key]["ms_per_complete"])
    for key in balances:
        print(key, balances[key]["unit_minus"]["raw"])


def trace_branch(job, samples, token):
    action = job.poll(None, token)
    launched = 0 if action == "start" else v.NEVER
    observed = 0
    for i, level in enumerate(samples, 1):
        action = job.poll(int(level), token)
        observed += 1
        if action == "start":
            if launched != v.NEVER:
                raise ValueError("Duplicated speculative job")
            launched = int(np.searchsorted(v.STAGES, i * v.FRAME_MS))
        if job.closed:
            break
    if not job.closed:
        action = job.cancel()
    if action != ("cancel" if launched != v.NEVER else "skip"):
        raise ValueError("Unauthorized private promotion")
    return launched, observed


def verify(expected, report_hash):
    if not report_hash or digest(DEV) != report_hash:
        raise ValueError("Expected a frozen development replay")
    report = json.loads(DEV.read_text())
    if digest(DATA) != report["raw_decisions_sha256"] or report["lock_sha256"] != expected:
        raise ValueError("Changed decisions")
    arms = ("unit", "raw", "duration")
    plans = {a: m.Planner.load(expected, a) for a in arms}
    with np.load(DATA, allow_pickle=False) as z:
        if z["signature"].item() != report["inputs"]["all_gate_digest"]:
            raise ValueError("Invalid gate identity")
        selected = {a: z[a] for a in arms}
        reference = {a: z["priority_" + a] for a in arms}
    n = report["inputs"]["data"]["gates"]
    clocks = {name: np.zeros(n) for name in arms}
    error = {name: 0.0 for name in arms}
    identities = []
    i = 0
    token = v.Snapshot((0,), b"parity-only")
    for row in read_manifest()["dev"]:
        keys, clock, trace, frames, unit = prior.clip(row)
        count = 0
        for ch, event in prior.stream_events(trace):
            if (ch, event.cut_ms) != tuple(keys[count]) or not np.array_equal(clock[count], event.timing):
                raise ValueError("Streaming gate mismatch")
            offset = event.cut_ms // v.FRAME_MS
            tail = trace[ch, offset : offset + len(v.TICKS)]
            identities.append([row["audio"], ch, event.cut_ms])
            for j in range(len(arms)):
                name = arms[(i + j) % len(arms)]
                started = perf_counter_ns()
                job = plans[name].begin(event, frames[count], unit[count])
                actual, _ = trace_branch(job, tail, token)
                clocks[name][i] = (perf_counter_ns() - started) / 1e6
                if actual != selected[name][i]:
                    raise ValueError(f"Changed streaming decision for {name}, index {i}")
                target = reference[name][i]
                finite = np.isfinite(target)
                if not np.array_equal(np.isfinite(job.scores), finite):
                    raise ValueError("Changed opportunities")
                error[name] = max(
                    error[name], float(np.max(np.abs(np.array(job.scores)[finite] - target[finite])))
                )
            count += 1
            i += 1
        if count != len(keys):
            raise ValueError("Missing gate")
    if i != n or identifier(identities) != report["inputs"]["all_gate_digest"] or max(error.values()) > 2e-4:
        raise ValueError(f"Unexpected replay, maximum discrepancy {max(error.values())}")
    result = {
        "ended_utc": timestamp(),
        "development_sha256": report_hash,
        "training_sha256": expected,
        "gates_per_arm": n,
        "synthetic_identity_for_parity_only": True,
        "authority_granted": False,
        "changed_decisions": 0,
        "max_score_error": error,
        "cached_begin_and_poll_ms": {
            a: {"mean": float(x.mean()), "p50": float(np.median(x)), "p95": float(np.quantile(x, 0.95))}
            for a, x in clocks.items()
        },
    }
    atomic(VERIFY, result)
    print("policy_verification", digest(VERIFY), result)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("train_data", "fit", "dev_data", "evaluate", "verify"))
    p.add_argument("--lock")
    p.add_argument("--report")
    args = p.parse_args()
    if str(os.getppid()) != os.environ.get("DRAFT_GUARD"):
        raise SystemExit("Use action_transfer_value_guard.py")
    manifest = read_manifest()
    if {r["source"] for r in manifest["train"]} & {r["source"] for r in manifest["dev"]}:
        raise ValueError("Overlapping source sets")
    if args.stage in ("train_data", "fit"):
        if m.LOCK.exists() or args.lock or args.report:
            raise ValueError("Training selection already frozen or unexpected lock")
        if args.stage == "train_data":
            print("training", m.prepare("train")["data"], flush=True)
        else:
            train()
    else:
        m.locked(args.lock)
        if args.stage == "dev_data":
            print("validation", m.prepare("dev")["data"], flush=True)
        elif args.stage == "evaluate":
            evaluate(args.lock)
        else:
            verify(args.lock, args.report)


if __name__ == "__main__":
    main()
