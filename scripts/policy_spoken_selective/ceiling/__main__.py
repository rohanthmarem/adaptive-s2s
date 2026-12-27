import argparse
import json
from collections import Counter
from pathlib import Path

from inkling_duplex.llm import Turn
from policy_spoken_capture import preflight
from policy_spoken_data import BASE, SPLITS, file_hash, locked_panel, read, write_new
from policy_spoken_question import delivery_fields
from policy_spoken_report import load_trials
from policy_spoken_selective import unmarked
from policy_spoken_selective.__main__ import EXP, SEAL, registration_selective
from policy_spoken_selective.replay import outcomes, replay_selective

RESULT = EXP / "ceiling.json"
SEMANTIC = {
    "appeal", "urgency", "hesitation", "uncertain", "heard", "inhale", "filler", "cutoff", "emphasis"
}
LEVELS = ("strict", "weak", "delivery", "affect", "unrestricted")


def allowance(text, cue):
    user = Turn("user", text, cue)
    fields = delivery_fields(text, cue)
    if fields is None:
        raise ValueError("Untrusted historical cue")
    _, end = json.JSONDecoder().raw_decode(cue)
    tags = set(cue[end + 1:].split())
    if unmarked(user):
        return "strict"
    if not fields:
        return "weak"
    if fields & SEMANTIC or "terminal=rise" in tags:
        return "unrestricted"
    if fields & {"arousal", "valence"} or any(t.startswith("tone=") and t != "tone=neutral" for t in tags):
        return "affect"
    return "delivery"


def ceiling(examples, level):
    allowed = set(LEVELS[:LEVELS.index(level) + 1])
    eligible = [(a, b) for k, a, b in examples if k in allowed]
    guarded = sum(a for _, a, _ in examples)
    gains = sum(b and not a for a, b in eligible)
    losses = sum(a and not b for a, b in eligible)
    return {
        "eligible": len(eligible),
        "available_gains": gains,
        "possible_losses": losses,
        "always_plain_if_allowed": guarded + gains - losses,
        "lower_bound": guarded - losses,
        "upper_bound": guarded + gains,
    }


def audit():
    if registration_selective() != read(SEAL) or replay_selective() != read(EXP / "replay.json"):
        raise ValueError("Incompatible cached matched pairs")
    spec = preflight(scoring=True)
    questions, metadata = locked_panel(spec)
    payload = {
        "method": file_hash(Path(__file__)),
        "verified_selections": file_hash(EXP / "replay.json"),
        "score": "first_hit",
        "population": "previously_seen_complete_first_turn_SD_QA_including_ASR_errors",
        "scope": "post_hoc_upper_and_lower_bounds_for_exact_guarded_or_plain_request_only",
        "choice": "can_choose_differently_per_recording_no_text_or_intent_restrictions",
        "cumulative": {
            "strict": "unmarked_or_explicit_missing",
            "weak": "also_empty_noisy_or_overlap",
            "delivery": "also_unprotected_pace_length_energy_and_terminal_except_rise",
            "affect": "also_arousal_valence_and_tone",
            "unrestricted": "also_rise_or_marked_communicative_events",
        },
    }
    for split in SPLITS:
        trials = load_trials(BASE / f"{split}_trials.jsonl")
        types = {k: allowance(t["heard"], t["cue"]) for k, t in trials.items()}
        scores = outcomes(trials, split, questions, metadata, spec)
        records = [
            (kind, scores[k, "guarded"]["first_hit"], scores[k, "text"]["first_hit"])
            for k, kind in types.items()
        ]
        payload[split] = {
            "n": len(records), "guarded": sum(a for _, a, _ in records), "channels": dict(Counter(types.values())),
            "non_model": sum(any(t["arms"][a]["source"] != "model" for a in ("guarded", "text")) for t in trials.values()),
            "bounds": {k: ceiling(records, k) for k in LEVELS},
        }
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("archive", "verify"))
    args = parser.parse_args()
    result = audit()
    if args.action == "archive":
        write_new(RESULT, result)
    elif read(RESULT) != result:
        raise ValueError("Changed upper bound")
    print(file_hash(RESULT))
