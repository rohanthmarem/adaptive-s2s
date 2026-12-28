from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from scripts import policy_prosody as primary

PLAN = primary.STUDY / "supplement.json"
RESULT = primary.STUDY / "consistency.json"
PLAN_SHA256 = "717f38d2900bf0d530f4e66fc03855fcbba7fcdd20f7a9ab9e044cc90d50df84"
INITIAL = "9b4ae4d438db21c76826ba6495ab5dd2d021d0b13339025e39b91e88e4ccbfd3"


def block(row):
    return (
        primary.field(row, primary.READER + ("participant_id",)),
        primary.field(row, primary.SCRIPT),
        primary.flag(primary.field(row, primary.TWO)),
    )


def alternatives(row):
    cue_fields = ("emoji1", "emoji2")
    if not all(key in row for key in cue_fields):
        return "absent_column", None
    cues = tuple(primary.emoji({"emoji": row[key]}) for key in cue_fields)
    if None in cues:
        return "unrecognized", None
    if cues[0] == cues[1]:
        return "same" if cues[0] else "both_blank", None
    kind = "yes" if all(cues) else "no"
    if kind != block(row)[2]:
        return "contrast_disagreement", None
    return "distinct_marked" if all(cues) else "marked_and_unmarked", tuple(sorted(cues))


def alternative_set(index, pair):
    return tuple(sorted(primary.emoji(index.paths[file][0]) for file in pair[0]))


def direct(row, name):
    value = row.get(name, "").strip().casefold()
    if value in {"different", "similar"}:
        return "yes" if name.startswith(value) else "no"
    return primary.flag(value)


def perception(left, right):
    first = direct(left, "different_sounding")
    second = direct(right, "similar_sounding")
    if first not in {"yes", "no"} or second not in {"yes", "no"}:
        return "unknown"
    if first == second:
        return "contradiction"
    return "different" if first == "yes" else "similar"


def cue_match(index, row):
    reader, script, kind = block(row)
    _, cues = alternatives(row)
    if not (reader and script and kind in {"yes", "no"}):
        return "incomplete_key", None
    if cues is None:
        return "unverified_alternatives", None
    takes = index.readings.get((reader, script), [])
    if any(primary.emoji(take) is None for take in takes):
        return "unresolved_source_cue", None
    selected = [[take for take in takes if primary.emoji(take) == cue] for cue in cues]
    if not all(selected):
        return "missing_source_alternative", None
    if any(len(rows) != 1 for rows in selected):
        return "multiple_takes_same_alternative", None
    names = [primary.field(rows[0], primary.FILENAME) for rows in selected]
    return index.resolve(dict(row, file1=names[0], file2=names[1]))


def assignment_key(row):
    _, cues = alternatives(row)
    listener = primary.field(row, primary.LISTENER)
    reader, script, kind = block(row)
    if reader and script and listener and cues is not None:
        return (reader, script, kind, cues, listener)
    return None


def cue_links(index, rows):
    reasons = Counter()
    assignments = defaultdict(lambda: defaultdict(list))
    incomplete = set()
    blocks = set()
    for row in rows:
        reason, pair = cue_match(index, row)
        if reason in {"unverified_alternatives", "incomplete_key"}:
            blocks.add(block(row))
        listener = primary.field(row, primary.LISTENER)
        if not listener:
            if pair is not None:
                incomplete.add(pair)
            reason = "missing_listener"
        elif pair is not None:
            assignments[pair][listener].append(row)
        reasons[reason] += 1
    primary.require(sum(reasons.values()) == len(rows), "lost_row")
    primary.require(
        sum(len(records) for by_voter in assignments.values() for records in by_voter.values())
        == reasons["linked"], "lost_assignment",
    )
    return dict(reasons), assignments, incomplete, blocks


def original_outcome(key, first, second, incomplete):
    one = {key: first[key]} if key in first else {}
    two = {key: second[key]} if key in second else {}
    result = primary.summarize_pairs(one, two, False, incomplete)
    primary.require(result["pair_union"] == 1, "pair_mismatch")
    return next(iter(result["pair_partition"]))


def validate_pair(index, pair, left, right):
    expected = alternative_set(index, pair)
    source = [record for voters in (left, right) for rows in voters.values() for record in rows]
    seen = [alternatives(row)[1] for row in source]
    if None in seen:
        return "unresolved_alternative_fields"
    if len(set(seen)) != 1:
        return "variable_alternative_fields"
    if seen[0] != expected:
        return "source_alternative_mismatch"
    return "exact_invariant_match"


def joint_status(left, right):
    support = 0
    for voter, rows in right.items():
        perception_state = perception(left[voter][0], rows[0])
        if perception_state == "contradiction":
            return "conflicting_audibility"
        if perception_state == "different" and primary.listener_vote(rows[0]) == "different_correct":
            support += 1
    if 3 * support < 2 * len(right):
        return "insufficient_corroborated_joint_agreement"
    return "metadata_consistent"


def voter_counts(first, second):
    matched = Counter()
    for key in first.keys() & second.keys():
        for voter in first[key].keys() & second[key].keys():
            left, right = first[key][voter], second[key][voter]
            if any(len({tuple(sorted(row.items())) for row in rows}) > 1 for rows in (left, right)):
                matched["duplicate_conflict"] += 1
            else:
                matched[perception(left[0], right[0])] += 1
    return dict(matched)


def review(index, first, second, incomplete, bad_blocks):
    initial, final, cue_states, threshold = Counter(), Counter(), Counter(), Counter()
    accepted = set()
    union = first.keys() | second.keys()
    for pair in union:
        left = first.get(pair, {})
        right = second.get(pair, {})
        reason = original_outcome(pair, first, second, incomplete)
        initial[reason] += 1
        cue_state = validate_pair(index, pair, left, right)
        cue_states[cue_state] += 1
        if reason == "meets_metadata_threshold":
            file = index.paths[pair[0][0]][0]
            if cue_state != "exact_invariant_match":
                reason = cue_state
            elif (*block(file)[:2], pair[3]) in bad_blocks:
                reason = "unresolved_assignment_block"
            else:
                reason = joint_status(left, right)
            if reason == "metadata_consistent":
                accepted.add(pair)
            threshold[reason] += 1
        final[reason] += 1
    primary.require(sum(final.values()) == sum(cue_states.values()) == len(union), "pair_accounting")
    primary.require(sum(threshold.values()) == initial["meets_metadata_threshold"], "threshold_loss")
    primary.require(len(accepted) == final["metadata_consistent"], "support_loss")
    return {
        "pair_union": len(union),
        "initial_partition": dict(initial),
        "all_linked_pair_cue_checks": dict(cue_states),
        "direct_audibility_on_shared_assignments": voter_counts(first, second),
        "threshold_partition": dict(threshold),
        "final_partition": dict(final),
        "consistent_pairs": len(accepted),
        "consistent_readers": len({pair[1] for pair in accepted}),
        "consistent_wordings": len({pair[2] for pair in accepted}),
        "consistent_contrast": primary.counts(pair[3] for pair in accepted),
    }, accepted


def summarize(tables):
    index = primary.RecordingIndex(tables[primary.AUDIO_META])
    a, b = tables[primary.RQ1], tables[primary.RQ2]
    _, first, missing_a = primary.collect_links(index, a)
    _, second, missing_b = primary.collect_links(index, b)
    screen, original = review(index, first, second, missing_a | missing_b, set())
    reasons_a, extra_a, uncertain_a, unresolved_a = cue_links(index, a)
    reasons_b, extra_b, uncertain_b, unresolved_b = cue_links(index, b)
    expanded, extended = review(
        index, extra_a, extra_b, uncertain_a | uncertain_b, unresolved_a | unresolved_b,
    )
    sets = [{assignment_key(row) for row in rows} - {None} for rows in (a, b)]
    fields = {
        "rq1_alternatives": primary.counts(alternatives(row)[0] for row in a),
        "rq2_alternatives": primary.counts(alternatives(row)[0] for row in b),
        "rq2_alternatives_by_pass": primary.counts(
            primary.flag(row["is_pass"]) + "_" + alternatives(row)[0] for row in b
        ),
        "rq1_different_sounding_by_target": primary.counts(
            direct(row, "different_sounding") + "_" + primary.flag(row["target"]) for row in a
        ),
        "extended_key_overlap_before_recording_check": primary.overlap(*sets),
        "incomplete_extended_keys": [sum(assignment_key(r) is None for r in rows) for rows in (a, b)],
    }
    return {
        "fields": fields,
        "original_contrast_subset": screen,
        "conditional_diagnostic": {
            "rq1_row_partition": reasons_a,
            "rq2_row_partition": reasons_b,
            "rq1": primary.assignment_stats(extra_a),
            "rq2": primary.assignment_stats(extra_b),
            "unresolved_blocks": len(unresolved_a | unresolved_b),
            "versus_original_subset": primary.overlap(original, extended),
            **expanded,
        },
        "original_consistency_survivors": len(original),
        "extra_conditional_matches_never_promoted": len(extended - original),
        "eligible_for_held_use": False,
        "verified_held_pairs": None,
        "total_reliable_population": None,
        "alternative_column_provenance": "undocumented",
        "spoken_word_equivalence": "unverified",
        "listener_reliability": "unverified",
    }


def report():
    plan = PLAN.read_bytes()
    primary.require(primary.digest(plan) == PLAN_SHA256, "supplement_changed")
    previous = primary.RESULT.read_bytes()
    primary.require(primary.digest(previous) == INITIAL, "initial_changed")
    primary.require(primary.encoded(primary.make_report()) == previous, "failed_replay")
    census = json.loads(previous)
    tables, inventory = primary.read_inputs()
    primary.require(inventory == census["sources"], "source_changed")
    primary.require(not any(item.get("malformed_rows") for item in inventory.values()), "bad_row")
    supplemental = summarize(tables)
    primary.require(
        supplemental["original_contrast_subset"]["initial_partition"]
        == census["linkage"]["pair_partition"],
        "original_denominators_changed",
    )
    return {
        "study": "P13",
        "phase": "post_schema_supplement",
        "program_sha256": primary.digest(Path(__file__).read_bytes()),
        "tests_sha256": primary.digest(
            (primary.ROOT / "tests/test_policy_prosody_consistency.py").read_bytes()
        ),
        "protocol_sha256": PLAN_SHA256,
        "predecessor_sha256": INITIAL,
        **supplemental,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["audit", "verify"])
    action = parser.parse_args().action
    result = report()
    raw = primary.encoded(result)
    if action == "audit":
        if not RESULT.exists():
            with RESULT.open("xb") as stream:
                stream.write(raw)
        print(raw.decode("utf-8"))
    primary.require(RESULT.read_bytes() == raw, "supplement_mismatch")
    print(action, primary.digest(raw))


if __name__ == "__main__":
    try:
        main()
    except primary.AuditFailure as error:
        sys.exit(str(error))
    except Exception as error:
        sys.exit(type(error).__name__)
