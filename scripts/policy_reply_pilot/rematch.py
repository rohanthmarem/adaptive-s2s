import argparse
from collections import Counter
from pathlib import Path

from inkling_duplex.turns import TurnSettings, TurnTaker
from policy_reply_pilot import EXP, HISTORY, INTEGRITY, LOCK, PROTOCOL, ROOT, WORK, read, save, sha, source_hash, stamp
from policy_reply_pilot.study import clean, counts, duration_matched, follow_up
from scripts.maptask_eval import match, load_records

BASE = ("text", "speaker", "role")
ROWS = WORK / "paired_training.json"
RESULT = EXP / "rematch.json"


def candidates():
    protocol = read(PROTOCOL)
    source_hash(INTEGRITY, protocol["integrity_sha256"])
    source_hash(HISTORY, protocol["context_sha256"])
    rows = load_records("train", labels=True)
    fields = ("id", *BASE, "next_reply", "next_status", "target", "dialogue", "frames", "overlap_frames", "group")
    records = [{k: row[k] for k in fields} for row in rows]
    del rows
    context = read(HISTORY)
    if [r["id"] for r in records] != context["ids"]:
        raise ValueError("Incorrect training context order")
    for r, history in zip(records, context["histories"], strict=True):
        r["prior"] = tuple(history[who]["text"] for who in ("self", "partner"))
        r["partner"] = r["prior"][1]
        if r["next_reply"] is not None and r["next_status"] != "partner":
            raise ValueError("Expected a classified next partner move")
    return records


def rebuild(records, task, *, restrictions=(), fields=(), ratio=None):
    table = {
        r["id"]: r for r in records
        if r[task] is not None and all(restrict(r) for restrict in restrictions)
    }
    pairs = match(table.values(), task=task, fields=BASE + fields, ratio=ratio)
    if len({k for pair in pairs for k in pair}) != 2 * len(pairs):
        raise ValueError("Matching reused a clip")
    return [(table[a], table[b]) for a, b in pairs]


def maximum(records, task):
    full = rebuild(records, task)
    if task == "target" and stamp([(a["id"], b["id"]) for a, b in full]) != read(LOCK)["ordered_pairs"]:
        raise ValueError("Original pairing changed")
    result = {"original": counts(full)}
    clean_rows = (lambda t: not t["overlap_frames"], lambda t: t["frames"] >= 2400)
    for label, fields, extra in (
        ("same_speaker_and_role", (), ()),
        ("same_dialogue", ("dialogue",), ()),
        ("same_prior", ("prior",), ()),
        ("same_any_nonempty_prior", ("prior",), (lambda t: any(t["prior"]),)),
        ("same_nonempty_partner_prior", ("partner",), (lambda t: t["partner"],)),
        ("same_both_nonempty_prior", ("prior",), (lambda t: all(t["prior"]),)),
        ("same_dialogue_and_nonempty_prior", ("dialogue", "prior"), (lambda t: any(t["prior"]),)),
    ):
        result[label] = {
            "unrestricted": counts(rebuild(records, task, restrictions=extra, fields=fields)),
            "clean_duration": counts(rebuild(records, task, restrictions=clean_rows + extra, fields=fields, ratio=1.25)),
        }
    return result


def endpoint(text, active):
    taker = TurnTaker(TurnSettings(), lambda a, b: text, lambda a, b: 1.0)
    taker.step(0.16, 1.0, 0.16, active)
    events = taker.step(0.42, 0.0, 0.02, active)
    if len(events) != 1:
        raise ValueError("Unexpected turn event")
    return events[0].kind


def original(pairs):
    rows = [t for pair in pairs for t in pair]
    clean_pairs = [(a, b) for a, b in pairs if clean(a, b) and duration_matched(a, b)]
    return {
        "clip_extent_at_least_120ms": sum(r["frames"] >= 2400 for r in rows),
        "endpoint_simulation": {
            "source": "canonical_words_only_assume_160ms_detected_voice_no_echo_no_learned_floor",
            "agent_active_throughout": dict(Counter(endpoint(t["text"], True) for t in rows)),
            "agent_silent": dict(Counter(endpoint(t["text"], False) for t in rows)),
            "actual_vad_or_barge_measurements": 0,
        },
        "clean_duration": {
            "population": counts(clean_pairs),
            "by_role": dict(Counter(a["role"] for a, _ in clean_pairs)),
            "partner_moves": follow_up(clean_pairs),
        },
        "partner_reply_contingency": dict(Counter(
            f'{a["next_act"]}__{b["next_act"]}' for a, b in pairs
            if a["next_reply"] is not None and b["next_reply"] is not None
        )),
    }


def audit():
    source_hash(ROWS, read(EXP / "analysis.json")[str(ROWS.relative_to(ROOT))])
    records = candidates()
    return {
        "binding": {
            "method": sha(Path(__file__)), "lock": sha(LOCK),
            "turns": sha(ROOT / "src/inkling_duplex/turns.py"),
            "matching": sha(ROOT / "scripts/maptask_eval.py"),
        },
        "universe": "train_only_diagnostic_max_cardinality_repair_independent_per_condition",
        "unit": "same_lexemes_same_speaker_same_role_no_clip_reuse_within_condition",
        "context": "last_complete_burst_at_least_160ms_before_onset_last_8_words_per_channel_in_6400ms",
        "clean_duration": "no_annotated_word_overlap_duration_ge_120ms_ratio_le_1.25",
        "original_only": original(read(ROWS)),
        "input_act_contrast": maximum(records, "target"),
        "observed_partner_act_contrast": maximum(records, "next_reply"),
        "verified_response_preferences": 0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("audit", "verify"))
    args = parser.parse_args()
    report = audit()
    if args.stage == "verify":
        if report != read(RESULT):
            raise ValueError("Changed rematch audit")
    else:
        save(RESULT, report)
    print(RESULT.name, sha(RESULT))


if __name__ == "__main__":
    main()
