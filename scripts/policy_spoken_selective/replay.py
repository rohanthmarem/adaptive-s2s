from collections import Counter
from types import SimpleNamespace

from inkling_duplex.llm import Turn
from policy_spoken_ablation.__main__ import structure
from policy_spoken_capture import CHOICE, preflight
from policy_spoken_data import BASE, SPLITS, locked_panel, read
from policy_spoken_question.replay import compare_rows, match, replay
from policy_spoken_question.screen import DIR, control_settings
from policy_spoken_report import load_trials, score_trials
from policy_spoken_selective.inputs import VARIANTS, choices, counts


def outcomes(trials, split, questions, metadata, spec):
    panel = [q for q in questions if q["split"] == split]
    development = spec["design"]["development"]
    arms = development if split == "dev" else [*development[:2], read(CHOICE)["winner"]]
    rows, _ = score_trials(trials, panel, metadata, spec, arms)
    labels = read(BASE / f"{split}_codes.json")
    by_arm = {}
    for row in rows:
        trial = trials[row["key"]]
        answer = trial["arms"][row["arm"]]
        row.update(structure(trial["heard"], answer["reply"], answer["tokens"]))
        for code in "COWD":
            row["review_" + code] = labels[row["audit"]] == code
        by_arm[row["key"], row["arm"]] = row
    return by_arm


def replay_selective():
    spec = preflight(scoring=True)
    settings = SimpleNamespace(**spec["runtime"]["settings"], planner=None, check=None, join_unspoken=False)
    if replay() != read(DIR / "replay_results.json"):
        raise ValueError("Changed decoder ledger or previous selections")
    questions, metadata = locked_panel(spec)
    reserved = {q["row"] for q in questions}
    other = [r["prompt"] for i, r in enumerate(metadata) if i not in reserved]
    result = {
        "remaining": counts(control_settings(), other),
        "lowercased": counts(control_settings(), map(str.lower, other)),
    }
    for split in SPLITS:
        trials = load_trials(BASE / f"{split}_trials.jsonl")
        reuse = {}
        for key, trial in trials.items():
            jobs = choices(settings, Turn("user", trial["heard"], trial["cue"]))
            reuse[key] = {v: match(job, trial["arms"]) for v, job in jobs.items()}
        rows = outcomes(trials, split, questions, metadata, spec)
        result[split] = {"n": len(trials)}
        for v in VARIANTS:
            pairs = [
                {"guarded": rows[k, "guarded"], "text": rows[k, "text"], "proposed": rows[k, arms[v]]}
                for k, arms in reuse.items() if arms[v] in ("guarded", "text")
            ]
            result[split][v] = {
                "matched": len(pairs),
                "reuse": dict(Counter(arms[v] for arms in reuse.values())),
                "text_keys": sorted(k for k, arms in reuse.items() if arms[v] == "text"),
                "scores": compare_rows(pairs),
            }
        if result[split]["broad"]["scores"] != read(DIR / "replay_results.json")[split]["scores"]:
            raise ValueError("Recomputed broad-gate outcomes disagree")
    return result
