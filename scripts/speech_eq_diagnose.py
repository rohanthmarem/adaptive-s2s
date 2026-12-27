import json
import subprocess
from pathlib import Path

import numpy as np

from scripts import speech_eq_data as data
from scripts import speech_eq_predict as pred
from scripts import speech_eq_score as score
from scripts.v6_cache import digest

REPORT = data.DESIGN.with_name("sensitivity.json")


def analyze(key, turns, split):
    score.binary(key, (len(key), 2))
    hits = {k: score.matches(v, key) for k, v in turns.items()}
    h = hits[split]
    stable = (h == h[:1]).all(axis=0)
    same = stable & h[0]
    opposite = stable & ~h[0]
    scores = {k: v.mean(axis=0) for k, v in hits.items()}
    all_turns = np.ones_like(same)

    def section(mask):
        return {
            k: {"n": int(mask.sum()), "turn_accuracy": float(x[mask].mean())}
            if mask.any()
            else None
            for k, x in scores.items()
        }

    def both(n):
        group = (opposite.sum(axis=1) == n) & stable.all(axis=1)
        return {
            k: {
                "n": int(group.sum()),
                "both_accuracy": float(hit[:, group].all(axis=-1).mean()),
            }
            if group.any()
            else None
            for k, hit in hits.items()
        }

    balanced = {}
    for label, hits_by_turn in scores.items():
        if not same.any() or not opposite.any():
            balanced[label] = None
        else:
            joint = 0.5 * (hits_by_turn[same].mean() + hits_by_turn[opposite].mean())
            balanced[label] = {"turn_accuracy": float(joint)}
    return {
        "all": section(all_turns),
        "same": section(same),
        "opposite": section(opposite),
        "balanced": balanced,
        "unstable": int((~stable).sum()),
        "zero_mismatches": both(0),
        "one_mismatch": both(1),
        "two_mismatches": both(2),
    }


def read_locked():
    for record in (pred.LOCK, score.RESULT):
        if (
            subprocess.check_output(["git", "show", f"HEAD:{record.as_posix()}"])
            != record.read_bytes()
        ):
            raise ValueError(
                "The original prediction lock and scores must be committed first"
            )
    index = data.index()
    decisions = pred.locked(index)
    key = score.labels(index)
    original = json.loads(score.RESULT.read_bytes())
    turns = {
        "situated": decisions["joint"]["situated"],
        "v5": decisions["v5"]["situated"],
        "partial9": decisions["partial9"]["situated"],
        "calm": decisions["joint"]["calm"],
        "warm": decisions["joint"]["warm_calm"],
        "borrowed": decisions["joint"]["borrowed"],
        "steady": decisions["joint"]["steady"],
        "rapport": decisions["joint"]["rapport"],
        "duration": decisions["probes"]["longer"],
        "slot_first": decisions["probes"]["slot_first"],
    }
    for role in ("situated", "calm", "borrowed", "steady", "rapport"):
        if (
            score.outcome(score.matches(turns[role], key))
            != original["scores"]["joint"][role]
        ):
            raise ValueError("Does not reproduce frozen scores")
    return key, turns


def report():
    key, turns = read_locked()
    return {
        "scope": "posthoc_conditioning_on_agreement_with_blind_predictions",
        "source": digest(Path(__file__)),
        "predictions": digest(pred.LOCK),
        "initial": digest(score.RESULT),
        "arms": {
            "calm": "joint_calm",
            "warm": "joint_warm_calm",
            "duration": "longer",
            "situated": "joint_situated",
            "v5": "v5_situated",
            "partial9": "partial9_situated",
        },
        "resampling_unit": "dialogue",
        "unstable": "excluded_from_conditioned_groups",
        "contrasts": {
            name: score.compare(
                score.matches(turns["situated"], key), score.matches(turns[name], key)
            )
            for name in ("calm", "duration", "steady", "rapport")
        },
        "conditions": {
            label: analyze(key, turns, label) for label in ("calm", "duration")
        },
    }


if __name__ == "__main__":
    value = report()
    score.write_once(REPORT, value)
    for group in value["conditions"].values():
        print(
            group["same"]["situated"],
            group["opposite"]["situated"],
            group["balanced"]["situated"],
        )
