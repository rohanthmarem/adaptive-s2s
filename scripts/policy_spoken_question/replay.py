import json
from collections import Counter
from types import SimpleNamespace

from inkling_duplex.llm import Turn
from policy_spoken_ablation.__main__ import structure
from policy_spoken_capture import CHOICE, preflight
from policy_spoken_data import BASE, DATA, SPLITS, acquire, digest, locked_panel, read
from policy_spoken_ledger import LEDGER, verify
from policy_spoken_question.screen import request
from policy_spoken_report import load_trials, score_trials
from policy_spoken_score import totals

MEASURES = ("first_hit", "alias_exact", "echo", "review_C", "review_O", "review_W", "review_D")


def match(job, observations):
    stamp = digest(json.dumps(job, sort_keys=True))
    matched = [
        arm for arm in ("guarded", "text")
        if observations[arm]["source"] == job["source"] and observations[arm]["request"] == stamp
    ]
    if not matched:
        return "unseen"
    if len({observations[a]["reply"] for a in matched}) > 1:
        return "ambiguous"
    return matched[0]


def compare_rows(rows):
    result = {a: totals([pair[a] for pair in rows], MEASURES) for a in ("guarded", "text", "proposed")}
    result["gained"] = sum(r["proposed"]["first_hit"] and not r["guarded"]["first_hit"] for r in rows)
    result["lost"] = sum(r["guarded"]["first_hit"] and not r["proposed"]["first_hit"] for r in rows)
    return result


def replay():
    spec = preflight(scoring=True)
    runtime = spec["runtime"]
    expected = read(BASE / "runtime.json")["decoder"]["config_sha256"]
    if digest(json.dumps(runtime["decoder"], sort_keys=True)) != expected:
        raise ValueError("Incompatible decoder")
    verify(read(LEDGER), spec)
    settings = SimpleNamespace(**runtime["settings"], planner=None, check=None, join_unspoken=False)
    acquire(DATA, spec["files"])
    questions, metadata = locked_panel(spec)
    result = {}
    for split in SPLITS:
        trials = load_trials(BASE / f"{split}_trials.jsonl")
        selections = {}
        for key, t in trials.items():
            route, job = request(settings, [Turn("user", t["heard"], t["cue"])])
            selections[key] = [route, match(job, t["arms"])]
        panel = [r for r in questions if r["split"] == split]
        dev = spec["design"]["development"]
        arms = dev if split == "dev" else [*dev[:2], read(CHOICE)["winner"]]
        rows, _ = score_trials(trials, panel, metadata, spec, arms)
        labels = read(BASE / f"{split}_codes.json")
        by_arm = {}
        for r in rows:
            t = trials[r["key"]]
            sample = t["arms"][r["arm"]]
            r.update(structure(t["heard"], sample["reply"], sample["tokens"]))
            for code in "COWD":
                r["review_" + code] = labels[r["audit"]] == code
            by_arm[r["key"], r["arm"]] = r
        pairs = [
            {"guarded": by_arm[key, "guarded"], "text": by_arm[key, "text"], "proposed": by_arm[key, chosen]}
            for key, (_, chosen) in selections.items() if chosen in ("guarded", "text")
        ]
        result[split] = {
            "n": len(trials),
            "matched": len(pairs),
            "routes": dict(Counter(path for path, _ in selections.values())),
            "reuse": dict(Counter(arm for _, arm in selections.values())),
            "scores": compare_rows(pairs),
            "selected_only": compare_rows([r for r in pairs if r["proposed"]["arm"] == "text"]),
            "strata": {
                field: {
                    key: compare_rows([r for r in pairs if r["guarded"][field] == key])
                    for key in sorted({r["guarded"][field] for r in pairs})
                }
                for field in ("asr", "region")
            },
            "selections": selections,
        }
    return result
